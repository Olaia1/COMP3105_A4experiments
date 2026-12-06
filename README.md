# COMP 3105A - Assignment 4

**Authors:** Olaia Cortés Amutio and Marta Zariquiegui Prieto

This repository contains the experiments conducted by both
team members during the development of Assignment 4.

## Olaia's files

- `A4experiments_Olaia.py`: all of Olaia's experiments (data loading, ResNet,
  training losses and strategies, prediction rules, experiment runner and
  command-line interface) and model evaluation.

## Marta's files

- `A4experiments_Marta.ipynb`: exploratory experiments.
- `A4Final_Marta.ipynb`: final ensemble and robustness tests.
- `A4codes_Marta.py`: implementation of the best proposed ensemble.

## Requirements

Python 3.10 or newer with `numpy`, `pillow`, `torch>=2.4`, `torchvision>=0.19`
and `scikit-learn` (the latter only for `A4experiments_Olaia.py`).

## Execution

All experiments use the dataset provided in the assignment, placed in one
folder (e.g. `A4data`) with `in-domain-train`, `out-domain-train`,
`in-domain-eval` and `out-domain-eval`, each with one sub-folder per class.
The notebooks can be executed in Google Colab. GPU acceleration is recommended.

Marta's exploratory notebook requires
`A4experiments_Olaia.py` in the working directory.

`A4experiments_Olaia.py` is run from the command line:

```bash
python A4experiments_Olaia.py --data A4data --round {1,2,3,4,all,final} [--only NAME ...] [--csv FILE] [--verbose]
```

- `--round`: `1` ablation (A-J), `2` follow-ups (K-N), `3` training strategies
  and prediction rules (P-U), `4` refinements of the final model (W0-W5),
  `all` rounds 1-3, `final` base of the final model (default).
- `--only`: run only the configurations whose name contains one of the given
  strings (e.g. `--only U_ W5`).
- `--csv`: save all result rows to a file. `--verbose`: print the loss per epoch.

It can also be imported (`from A4experiments_Olaia import *`); the
configurations are the dictionaries `ROUND1` to `ROUND4`, `FINAL` and the
defaults in `BASE`. Results on GPU vary by about ±0.01 between runs.

## Final submission: 
Olaia's model was selected for the final submission and is
submitted separately (configuration `W5` of round 4). Further details,
experimental results and design decisions are provided in the assignment report.****

Olaia's model was selected for the final submission and is
submitted separately (configuration `W5` of round 4). Further details,
experimental results and design decisions are provided in the assignment report. and design decisions are provided in the assignment report.
