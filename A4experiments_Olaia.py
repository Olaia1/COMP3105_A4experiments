"""
A4experiments.py -- every experiment of the COMP 3105A A4 project in one file.

Usage, installation and the list of experiments are documented in README.md.

Pipeline overview
-----------------
1. Images are read once, resized to a small square and cached in RAM (PIL objects).
2. A small ResNet is trained from scratch (no pretrained weights, no external data):
     * cross-entropy (label smoothing) on the labelled in-domain images;
     * optionally a "uniform-output" loss on the unlabelled out-domain images, and/or a binary
       domain-detector head (in-domain vs out-domain).
3. Prediction rules decide which images are "flagged" as out-of-domain; flagged images receive a
   random (seeded) class, the others the arg-max class. Thresholds are quantiles of held-out
   in-domain TRAINING scores, so no evaluation data is needed to set them.
4. run() trains each configuration once and evaluates one rule (or sweeps all rules).

Score used everywhere:  score = in_acc - 0.4 * |out_acc - 0.1|.
"""
import argparse
import copy
import csv
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".ppm", ".tif", ".tiff")
# Fixed constants used only to rescale pixel values (not statistics of any other dataset).
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# =========================================================================================
# Configuration
# =========================================================================================
# BASE holds the default value of every option. Each experiment below overrides some of them.
BASE = dict(
    # --- input / optimisation -------------------------------------------------------
    img_size=96,            # network input resolution (square)
    cache_size=112,         # images are resized once to this size and kept in RAM (>= img_size)
    epochs=30,
    batch_size=64,          # images per domain in every step (in-domain batch + out-domain batch)
    lr=2e-3,                # peak learning rate of the OneCycle schedule
    weight_decay=5e-4,      # AdamW weight decay
    wd_skip_norm=False,     # True: no weight decay on BatchNorm and bias parameters
    label_smoothing=0.1,
    width=32,               # base channel width w of the ResNet (channels w, 2w, 4w, 8w)
    dropout=0.3,
    augment=True,           # random crop / flip / colour jitter / grayscale on training images
    # --- use of the unlabelled out-domain images ----------------------------------------
    ood_mode="both",        # training losses: 'none' | 'uniform' | 'detector' | 'both'
    lambda_uniform=1.0,     # weight of the uniform-output loss
    lambda_domain=1.0,      # weight of the domain-detector loss
    # --- extra training strategies (round 3) ----------------------------------------------
    ema_decay=0.0,          # exponential moving average of the weights (0 = off)
    cutmix_p=0.0,           # probability of applying CutMix to an in-domain batch
    rot_weight=0.0,         # weight of the rotation-prediction auxiliary loss (0 = off)
    out_aug_strong=False,   # stronger augmentation for out-domain training images only
    n_models=1,             # number of networks (different seeds) averaged at prediction time
    # --- prediction ------------------------------------------------------------------------
    tta=True,               # average predictions over the image and its horizontal flip
    rule="argmax",          # prediction rule, see Model.predict
    tau_dom=0.5,            # domain-head threshold used when there is no hold-out calibration
    holdout=0.0,            # fraction of the TRAIN data held out to calibrate thresholds
    fpr=0.10,               # target fraction of held-out in-domain images that get flagged
    hand_clf="lr",          # classical detector: 'lr' (logistic regression) or 'gb' (boosting)
    sweep=False,            # True: evaluate every rule in RULES x fprs after training
    # --- misc ------------------------------------------------------------------------------
    amp=True,               # mixed precision (only used on GPU)
    seed=0,
    num_workers=2,          # DataLoader workers
)
# Rules: 'argmax' | 'sample' | 'msp' | 'dom' | 'hand' and '+' combinations (flag if ANY fires).
RULES = ("argmax", "sample", "msp", "hand", "msp+hand", "dom", "msp+dom", "msp+dom+hand")

# Shared overrides.
_S64 = dict(img_size=64, cache_size=72)                                    # 64 px inputs
_R3 = dict(**_S64, epochs=50, ema_decay=0.999, holdout=0.1, sweep=True)    # round-3 settings

# Round 1: 96 px, 30 epochs, no hold-out. Rules: A-C plain arg-max, D-J domain-head rule.
ROUND1 = {
    "A_baseline(no aug, no out)": dict(ood_mode="none", augment=False),
    "B_aug, no out":              dict(ood_mode="none"),
    "C_aug+uniform":              dict(ood_mode="uniform"),
    "D_aug+detector":             dict(ood_mode="detector", rule="dom"),
    "E_aug+both":                 dict(ood_mode="both", rule="dom"),
    "F_both, no TTA":             dict(ood_mode="both", rule="dom", tta=False),
    "G_both, lambda_u=2":         dict(ood_mode="both", rule="dom", lambda_uniform=2.0),
    "H_both, tau=0.7":            dict(ood_mode="both", rule="dom", tau_dom=0.7),
    "I_both, 64px":               dict(ood_mode="both", rule="dom", **_S64),
    "J_both, width=48":           dict(ood_mode="both", rule="dom", width=48),
}
# Round 2: lower resolution, higher detector threshold, longer training.
ROUND2 = {
    "K_uniform, 64px":            dict(ood_mode="uniform", **_S64),
    "L_both, tau=0.8":            dict(ood_mode="both", rule="dom", tau_dom=0.8),
    "M_both, 64px, tau=0.7":      dict(ood_mode="both", rule="dom", tau_dom=0.7, **_S64),
    "N_uniform, 64px, ep=50":     dict(ood_mode="uniform", epochs=50, **_S64),
}
# Round 3: EMA + 10% hold-out + sweep over all prediction rules (thresholds from the hold-out).
ROUND3 = {
    "P_uniform+EMA":       dict(ood_mode="uniform", **_R3),
    "Q_P+CutMix":          dict(ood_mode="uniform", cutmix_p=0.5, **_R3),
    "R_P+strong_out_aug":  dict(ood_mode="uniform", out_aug_strong=True, **_R3),
    "S_both(det head)":    dict(ood_mode="both", **_R3),
    "T_both x3 ensemble":  dict(ood_mode="both", n_models=3, **_R3),
    "U_both+rot aux":      dict(ood_mode="both", rot_weight=0.3, **_R3),
}
# Model submitted in A4codes.py: configuration P + reject-by-confidence rule at fpr = 0.05.
FINAL = dict(ood_mode="uniform", rule="msp", fpr=0.05, **{**_R3, "sweep": False})
# Round 4: refinements of the final model (A4codes2.py = W5). Each change is also
# tested alone to see which one helps: stronger weight decay (not applied to BatchNorm/biases),
# a wider network, and longer training.
ROUND4 = {
    "W0_final (A4codes.py)":       dict(FINAL),
    "W1_weight decay 0.05":        dict(FINAL, weight_decay=0.05, wd_skip_norm=True),
    "W2_width 48":                 dict(FINAL, width=48),
    "W3_epochs 80":                dict(FINAL, epochs=80),
    "W4_all three, 80 epochs":     dict(FINAL, weight_decay=0.05, wd_skip_norm=True, width=48, epochs=80),
    "W5_all three, 150 (A4codes2)": dict(FINAL, weight_decay=0.05, wd_skip_norm=True, width=48, epochs=150),
}


def score(in_acc, out_acc):
    """Official performance measure of the assignment."""
    return in_acc - 0.4 * abs(out_acc - 0.1)


def set_seed(seed):
    """Seed python, numpy and torch (CPU and GPU) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================================================================================
# Data loading
# =========================================================================================
def _list_images(root):
    """Return (paths, labels, class_names) for a folder whose sub-folders are the classes."""
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    paths, labels = [], []
    for ci, c in enumerate(classes):
        for f in sorted(os.listdir(os.path.join(root, c))):
            if f.lower().endswith(IMG_EXT):
                paths.append(os.path.join(root, c, f))
                labels.append(ci)
    return paths, labels, classes


def _collect_out_paths(root):
    """All image files below the (unlabelled) out-domain folder; labels are never used."""
    paths = []
    for r, _, fs in os.walk(root):
        paths += [os.path.join(r, f) for f in fs if f.lower().endswith(IMG_EXT)]
    return sorted(paths)


def _load_pil(paths, size):
    """Read images, convert to RGB and resize to (size, size). Done once, results kept in RAM."""
    out = []
    for p in paths:
        with Image.open(p) as im:
            out.append(im.convert("RGB").resize((size, size), Image.BILINEAR))
    return out


def _load_eval(path, size):
    """Cached PIL images and labels of an evaluation folder."""
    paths, labels, _ = _list_images(path)
    return _load_pil(paths, size), labels


def _split(n, frac, seed):
    """Random split of range(n) into (train_indices, held_out_indices)."""
    perm = np.random.RandomState(seed).permutation(n)
    n_val = int(round(frac * n))
    return perm[n_val:], perm[:n_val]


class CachedImages(Dataset):
    """In-memory dataset: (PIL image, label) pairs with a torchvision transform applied on access."""

    def __init__(self, imgs, labels, transform):
        self.imgs, self.labels, self.transform = imgs, labels, transform

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        return self.transform(self.imgs[i]), self.labels[i]


def make_transforms(cfg):
    """Return (train_transform, test_transform). Training uses augmentation if cfg['augment']."""
    s = cfg["img_size"]
    norm = transforms.Normalize(MEAN, STD)
    if cfg["augment"]:
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(s, scale=(0.5, 1.0)),   # random crop, then resize to s x s
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
            transforms.RandomGrayscale(0.1),                      # discourages relying on colour alone
            transforms.ToTensor(), norm])
    else:
        train_tf = transforms.Compose([transforms.Resize((s, s)), transforms.ToTensor(), norm])
    test_tf = transforms.Compose([transforms.Resize((s, s)), transforms.ToTensor(), norm])
    return train_tf, test_tf


def _out_transform(cfg, default_tf):
    """Transform for out-domain training images (stronger than the default if out_aug_strong)."""
    if not cfg["out_aug_strong"]:
        return default_tf
    return transforms.Compose([
        transforms.RandomResizedCrop(cfg["img_size"], scale=(0.25, 1.0)),
        transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.4, 0.4, 0.4, 0.05),
        transforms.RandomGrayscale(0.2), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def hand_features(imgs):
    """Hand-crafted image statistics used by the classical domain detector ('hand' rule).

    Per image: mean/std of RGB and HSV channels, brightness of the image border vs the centre
    (backgrounds), fraction of very bright pixels, horizontal/vertical edge energy and a
    6x4x4 HSV histogram. Returns an array of shape (n_images, n_features).
    """
    feats, b = [], 6                                   # b = border width in pixels
    for im in imgs:
        a = np.asarray(im, dtype=np.float32) / 255.0
        hsv = np.asarray(im.convert("HSV"), dtype=np.float32) / 255.0
        g = a.mean(2)                                  # grayscale
        border = np.concatenate([g[:b].ravel(), g[-b:].ravel(), g[:, :b].ravel(), g[:, -b:].ravel()])
        gx, gy = np.abs(np.diff(g, axis=1)).mean(), np.abs(np.diff(g, axis=0)).mean()
        hist = np.histogramdd(hsv.reshape(-1, 3), bins=(6, 4, 4), range=((0, 1),) * 3)[0].ravel()
        hist = hist / max(hist.sum(), 1.0)
        feats.append(np.concatenate([
            a.mean((0, 1)), a.std((0, 1)), hsv.mean((0, 1)), hsv.std((0, 1)),
            [border.mean(), border.std(), g[b:-b, b:-b].mean(), (g > 0.9).mean(), gx, gy], hist]))
    return np.stack(feats)


# =========================================================================================
# Network and training helpers
# =========================================================================================
class BasicBlock(nn.Module):
    """Residual block: conv3x3-BN-ReLU-conv3x3-BN plus a skip connection (1x1 conv if shapes differ)."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.short is None else self.short(x)))


class ResNet(nn.Module):
    """Small ResNet trained from scratch with three heads on shared features:
    class logits (cls), a domain logit (dom: in=0 / out=1) and rotation logits (rot, optional task).
    """

    def __init__(self, n_classes, width=32, dropout=0.3):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv2d(3, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU())
        self.layers = nn.Sequential(
            BasicBlock(w, w, 1), nn.MaxPool2d(2),
            BasicBlock(w, 2 * w, 2), BasicBlock(2 * w, 2 * w, 1),
            BasicBlock(2 * w, 4 * w, 2), BasicBlock(4 * w, 4 * w, 1),
            BasicBlock(4 * w, 8 * w, 2))
        self.pool = nn.AdaptiveAvgPool2d(1)            # global average pooling: any input size works
        self.drop = nn.Dropout(dropout)
        self.cls = nn.Linear(8 * w, n_classes)
        self.dom = nn.Linear(8 * w, 1)
        self.rot = nn.Linear(8 * w, 4)

    def feats(self, x):
        """Shared feature vector (after global pooling and dropout)."""
        return self.drop(self.pool(self.layers(self.stem(x))).flatten(1))

    def forward(self, x):
        """Return (class logits, domain logit)."""
        h = self.feats(x)
        return self.cls(h), self.dom(h).squeeze(1)

    def forward_rot(self, x):
        """Rotation logits for the self-supervised auxiliary task."""
        return self.rot(self.feats(x))


class EMA:
    """Exponential moving average of all weights and BatchNorm buffers (used as the final network)."""

    def __init__(self, net, decay):
        self.ema = copy.deepcopy(net).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.step = decay, 0

    @torch.no_grad()
    def update(self, net):
        self.step += 1
        d = min(self.decay, (1 + self.step) / (10 + self.step))   # warm-up: small decay at the start
        for e, p in zip(self.ema.state_dict().values(), net.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(p.detach(), alpha=1 - d)
            else:
                e.copy_(p)                                          # integer buffers (BN step counters)


def cutmix(x, y, alpha=1.0):
    """CutMix: paste a random box from a shuffled copy of the batch. Returns x, y_a, y_b, lam (kept area)."""
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    H, W = x.shape[2], x.shape[3]
    rh, rw = int(H * np.sqrt(1 - lam)), int(W * np.sqrt(1 - lam))
    cy, cx = np.random.randint(H), np.random.randint(W)
    y1, y2 = np.clip(cy - rh // 2, 0, H), np.clip(cy + rh // 2, 0, H)
    x1, x2 = np.clip(cx - rw // 2, 0, W), np.clip(cx + rw // 2, 0, W)
    x = x.clone()
    x[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
    return x, y, y[idx], 1 - ((y2 - y1) * (x2 - x1)) / float(H * W)


def _rot_batch(x):
    """Rotation task: shuffle the batch, split it in 4 chunks, rotate chunk k by k*90 degrees (label k)."""
    x = x[torch.randperm(x.size(0), device=x.device)]
    chunks = x.chunk(4)
    xr = torch.cat([torch.rot90(c, k, (2, 3)) for k, c in enumerate(chunks)])
    yr = torch.cat([torch.full((c.size(0),), k, device=x.device, dtype=torch.long)
                    for k, c in enumerate(chunks)])
    return xr, yr


def _train_one(cfg, in_pil, in_y, out_pil, n_classes, seed, verbose=False):
    """Train ONE network and return it (the EMA copy if ema_decay > 0).

    Every step builds a mixed batch [in-domain ; out-domain] and sums the enabled losses:
      supervised CE on the in-domain part, uniform-output loss and/or domain BCE on the out-domain
      part, plus optional CutMix and rotation-prediction terms.
    """
    set_seed(seed)
    train_tf, _ = make_transforms(cfg)
    in_ds = CachedImages(in_pil, in_y, train_tf)
    use_out = cfg["ood_mode"] != "none" and len(out_pil) > 0
    out_ds = CachedImages(out_pil, [0] * len(out_pil), _out_transform(cfg, train_tf)) if use_out else None
    bs = min(cfg["batch_size"], len(in_ds))
    in_loader = DataLoader(in_ds, batch_size=bs, shuffle=True, drop_last=True,
                           num_workers=cfg["num_workers"], pin_memory=True)
    out_loader = DataLoader(out_ds, batch_size=min(bs, len(out_ds)), shuffle=True, drop_last=True,
                            num_workers=cfg["num_workers"], pin_memory=True) if use_out else None

    net = ResNet(n_classes, cfg["width"], cfg["dropout"]).to(DEVICE)
    if cfg["wd_skip_norm"]:      # weight decay only on weight matrices / kernels (ndim > 1)
        groups = [dict(params=[p for p in net.parameters() if p.ndim > 1], weight_decay=cfg["weight_decay"]),
                  dict(params=[p for p in net.parameters() if p.ndim <= 1], weight_decay=0.0)]
    else:
        groups = net.parameters()
    opt = torch.optim.AdamW(groups, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], pct_start=0.2,
                                                total_steps=cfg["epochs"] * len(in_loader))
    amp = cfg["amp"] and DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)     # loss scaling for mixed precision
    ema = EMA(net, cfg["ema_decay"]) if cfg["ema_decay"] > 0 else None
    use_unif = use_out and cfg["ood_mode"] in ("uniform", "both")
    use_dom = use_out and cfg["ood_mode"] in ("detector", "both")

    def cycle(loader):                                      # endless iterator over the out-domain loader
        while True:
            for b in loader:
                yield b
    out_iter = cycle(out_loader) if use_out else None

    for ep in range(cfg["epochs"]):
        net.train()
        tot = 0.0
        for x_in, y_in in in_loader:
            x_in, y_in = x_in.to(DEVICE), y_in.to(DEVICE)
            use_cm = cfg["cutmix_p"] > 0 and np.random.rand() < cfg["cutmix_p"]
            if use_cm:
                x_in, ya, yb, lam = cutmix(x_in, y_in)
            n_in = x_in.size(0)
            if use_out:
                x_out, _ = next(out_iter)
                x = torch.cat([x_in, x_out.to(DEVICE)])     # first n_in rows: in-domain, rest: out-domain
            else:
                x = x_in
            with torch.autocast(device_type=DEVICE.type, enabled=amp):
                logits, dom = net(x)
                ls = cfg["label_smoothing"]
                # supervised loss on the in-domain part only
                if use_cm:
                    loss = (lam * F.cross_entropy(logits[:n_in], ya, label_smoothing=ls)
                            + (1 - lam) * F.cross_entropy(logits[:n_in], yb, label_smoothing=ls))
                else:
                    loss = F.cross_entropy(logits[:n_in], y_in, label_smoothing=ls)
                if use_unif:
                    # KL(uniform || softmax) up to a constant = -mean_k log p_k on out-domain images
                    loss = loss + cfg["lambda_uniform"] * (-F.log_softmax(logits[n_in:].float(), 1).mean())
                if use_dom:
                    # domain targets: 0 for in-domain rows, 1 for out-domain rows
                    tgt = torch.cat([torch.zeros(n_in), torch.ones(x.size(0) - n_in)]).to(DEVICE)
                    loss = loss + cfg["lambda_domain"] * F.binary_cross_entropy_with_logits(dom.float(), tgt)
                if cfg["rot_weight"] > 0:
                    xr, yr = _rot_batch(x)
                    loss = loss + cfg["rot_weight"] * F.cross_entropy(net.forward_rot(xr), yr)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update(net)
            tot += loss.item()
        if verbose:
            print(f"  seed {seed} epoch {ep + 1}/{cfg['epochs']} loss {tot / len(in_loader):.4f}")
    return ema.ema if ema is not None else net.eval()


# =========================================================================================
# Model: ensemble + optional classical detector + calibrated rejection rules
# =========================================================================================
class Model:
    """Trained network(s) plus everything needed to predict with any rule in RULES."""

    def __init__(self, nets, classes, cfg, hand):
        self.nets, self.classes, self.cfg, self.hand = nets, classes, cfg, hand
        _, self.test_tf = make_transforms(cfg)
        self.val_in = self.val_in_y = self.val_out = None   # hold-out outputs (set by learn)
        # thresholds: tau_c (confidence), tau_d (domain head), tau_h (classical detector)
        self.tau_c, self.tau_d, self.tau_h = 0.0, cfg["tau_dom"], 0.5

    @torch.no_grad()
    def outputs(self, pil):
        """Compute, for a list of PIL images, the ensemble/TTA-averaged class probabilities,
        domain-head probability and classical-detector probability."""
        loader = DataLoader(CachedImages(pil, [0] * len(pil), self.test_tf),
                            batch_size=128, shuffle=False, num_workers=0)
        P, D = [], []
        for x, _ in loader:
            x = x.to(DEVICE)
            pr, dm, n = 0, 0, 0
            for net in self.nets:
                net.eval()
                for v in ([x, torch.flip(x, dims=[3])] if self.cfg["tta"] else [x]):
                    lg, d = net(v)
                    pr = pr + F.softmax(lg.float(), 1)
                    dm = dm + torch.sigmoid(d.float())
                    n += 1
            P.append((pr / n).cpu())
            D.append((dm / n).cpu())
        ph = (torch.tensor(self.hand.predict_proba(hand_features(pil))[:, 1], dtype=torch.float32)
              if self.hand is not None else torch.zeros(len(pil)))
        return dict(probs=torch.cat(P), p_dom=torch.cat(D), p_hand=ph)

    def calibrate(self, fpr):
        """Set thresholds as quantiles of the held-out IN-DOMAIN scores so that about `fpr` of
        in-domain images get flagged. No evaluation data is involved."""
        if self.val_in is None:
            return
        v = self.val_in
        self.tau_c = float(np.quantile(v["probs"].max(1).values.numpy(), fpr))   # flag LOW confidence
        self.tau_d = float(np.quantile(v["p_dom"].numpy(), 1 - fpr))              # flag HIGH p(out)
        self.tau_h = float(np.quantile(v["p_hand"].numpy(), 1 - fpr))

    def _flags(self, outs, rule):
        """Boolean tensor: True where the rule considers the image out-of-domain."""
        tokens = set(rule.split("+"))
        flag = torch.zeros(len(outs["probs"]), dtype=torch.bool)
        if "msp" in tokens:                                  # max softmax probability below threshold
            flag |= outs["probs"].max(1).values < self.tau_c
        if "dom" in tokens:                                  # learned domain head
            flag |= outs["p_dom"] > self.tau_d
        if "hand" in tokens:                                 # classical detector
            flag |= outs["p_hand"] > self.tau_h
        return flag

    def predict(self, outs, rule=None):
        """Predicted classes. 'argmax': no flagging; 'sample': draw from p(x); otherwise flagged
        images get a random class (fixed seed) and the rest the arg-max class."""
        rule = rule or self.cfg["rule"]
        probs = outs["probs"]
        g = torch.Generator().manual_seed(self.cfg["seed"])
        if rule == "argmax":
            return probs.argmax(1)
        if rule == "sample":
            return torch.multinomial(probs, 1, generator=g).squeeze(1)
        rnd = torch.randint(0, probs.size(1), (len(probs),), generator=g)
        return torch.where(self._flags(outs, rule), rnd, probs.argmax(1))


def learn(path_in, path_out, cfg=None, verbose=False):
    """Train a Model from a labelled in-domain folder and an unlabelled out-domain folder."""
    cfg = {**BASE, **(cfg or {})}
    set_seed(cfg["seed"])
    in_paths, in_y, classes = _list_images(path_in)
    in_pil = _load_pil(in_paths, cfg["cache_size"])
    out_pil = _load_pil(_collect_out_paths(path_out), cfg["cache_size"]) if cfg["ood_mode"] != "none" else []

    # hold out part of the training data; it is used only to calibrate thresholds
    tr_i, va_i = _split(len(in_pil), cfg["holdout"], cfg["seed"])
    tr_o, va_o = _split(len(out_pil), cfg["holdout"], cfg["seed"] + 1)
    in_tr, y_tr = [in_pil[i] for i in tr_i], [in_y[i] for i in tr_i]
    out_tr = [out_pil[i] for i in tr_o]

    # classical detector (only needed for the 'hand' rule): in-train = 0, out-train = 1
    hand = None
    if len(out_tr) > 0 and (cfg["sweep"] or "hand" in cfg["rule"]):
        X = np.vstack([hand_features(in_tr), hand_features(out_tr)])
        yd = np.r_[np.zeros(len(in_tr)), np.ones(len(out_tr))]
        if cfg["hand_clf"] == "gb":
            hand = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1).fit(X, yd)
        else:
            hand = make_pipeline(StandardScaler(), LogisticRegression(
                C=1.0, max_iter=2000, class_weight="balanced")).fit(X, yd)

    nets = [_train_one(cfg, in_tr, y_tr, out_tr, len(classes), cfg["seed"] + 100 * m, verbose)
            for m in range(cfg["n_models"])]
    model = Model(nets, classes, cfg, hand)

    if len(va_i) > 0:                                        # outputs on the hold-out, then thresholds
        model.val_in = model.outputs([in_pil[i] for i in va_i])
        model.val_in_y = torch.tensor([in_y[i] for i in va_i])
        if len(va_o) > 0:
            model.val_out = model.outputs([out_pil[i] for i in va_o])
        model.calibrate(cfg["fpr"])
    return model


def compute_accuracy(path_eval, model, rule=None):
    """Accuracy of `model` on an evaluation folder (in- or out-domain), no adaptation."""
    pil, labels = _load_eval(path_eval, model.cfg["cache_size"])
    pred = model.predict(model.outputs(pil), rule)
    return (pred == torch.tensor(labels)).float().mean().item()


# =========================================================================================
# Experiment runner
# =========================================================================================
def run(experiments, paths, rules=RULES, fprs=(0.05, 0.15), verbose=False):
    """Train every configuration once and evaluate it on the handout evaluation folders.

    experiments: dict name -> config overrides.   paths: dict with in_train/out_train/in_eval/out_eval.
    If a config has sweep=True, every rule in `rules` is evaluated for every fpr in `fprs`
    (thresholds are re-calibrated each time, without retraining); otherwise only cfg['rule'] is used.
    Returns a list of dict rows (config, rule, fpr, in_acc, out_acc, score, train_s).
    """
    rows = []
    for name, over in experiments.items():
        t0 = time.time()
        cfg = {**BASE, **over}
        m = learn(paths["in_train"], paths["out_train"], cfg, verbose)
        t_train = time.time() - t0
        pil_i, y_i = _load_eval(paths["in_eval"], cfg["cache_size"])
        pil_o, y_o = _load_eval(paths["out_eval"], cfg["cache_size"])
        oi, oo = m.outputs(pil_i), m.outputs(pil_o)          # network outputs computed once per config
        y_i, y_o = torch.tensor(y_i), torch.tensor(y_o)
        print(f"--- {name}  (training {t_train:.0f}s)")
        if cfg["sweep"]:
            todo = []
            for rule in rules:
                tokens = set(rule.split("+"))
                if "dom" in tokens and cfg["ood_mode"] not in ("detector", "both"):
                    continue                                 # no trained domain head in this config
                if "hand" in tokens and m.hand is None:
                    continue                                 # classical detector not fitted
                todo += [(rule, None)] if rule in ("argmax", "sample") else [(rule, f) for f in fprs]
        else:
            todo = [(cfg["rule"], cfg["fpr"] if m.val_in is not None else None)]
        for rule, fpr in todo:
            if fpr is not None:
                m.calibrate(fpr)
            ia = (m.predict(oi, rule) == y_i).float().mean().item()
            oa = (m.predict(oo, rule) == y_o).float().mean().item()
            rows.append(dict(config=name, rule=rule, fpr=fpr, in_acc=ia, out_acc=oa,
                             score=score(ia, oa), train_s=t_train))
            f = "  -  " if fpr is None else f"{fpr:.2f}"
            print(f"{name:27s} {rule:13s} fpr={f}  in={ia:.3f} out={oa:.3f} score={score(ia, oa):.3f}")
    return rows


def top(rows, n=8):
    """Print the n best rows by score."""
    for r in sorted(rows, key=lambda r: -r["score"])[:n]:
        f = "-" if r["fpr"] is None else f"{r['fpr']:.2f}"
        print(f"{r['config']:27s} {r['rule']:13s} fpr={f:5s} in={r['in_acc']:.3f} "
              f"out={r['out_acc']:.3f} score={r['score']:.3f}")


def save_csv(rows, path):
    """Write the result rows to a CSV file."""
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    """Command-line entry point (see README.md for examples)."""
    ap = argparse.ArgumentParser(description="COMP 3105 A4 experiments")
    ap.add_argument("--data", default="A4data", help="folder containing the four handout folders")
    ap.add_argument("--round", default="final", choices=["1", "2", "3", "4", "all", "final"])
    ap.add_argument("--only", nargs="*", default=None, help="run only configs whose name contains any of these")
    ap.add_argument("--csv", default=None, help="save all result rows to this CSV file")
    ap.add_argument("--verbose", action="store_true", help="print the loss of every epoch")
    a = ap.parse_args()

    paths = {k: os.path.join(a.data, d) for k, d in [
        ("in_train", "in-domain-train"), ("out_train", "out-domain-train"),
        ("in_eval", "in-domain-eval"), ("out_eval", "out-domain-eval")]}
    sets = {"1": ROUND1, "2": ROUND2, "3": ROUND3, "4": ROUND4,
            "final": {"FINAL_P+msp(fpr=0.05)": FINAL}, "all": {**ROUND1, **ROUND2, **ROUND3}}
    exps = sets[a.round]
    if a.only:
        exps = {k: v for k, v in exps.items() if any(s in k for s in a.only)}
    rows = run(exps, paths, verbose=a.verbose)
    print("\n=== best results ===")
    top(rows, 10)
    if a.csv and rows:
        save_csv(rows, a.csv)


if __name__ == "__main__":
    main()
