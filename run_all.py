"""Run every experiment, then build plots, metrics and the README results section.

    python run_all.py                 # full run
    python run_all.py --epochs 2      # shorter run for a quick check
"""

import argparse

from src.config import EXPERIMENTS
from src.report import build_report
from src.train import run_experiment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=None, help="override epochs for every run")
    parser.add_argument("--subset", type=int, default=None, help="use only N training images")
    args = parser.parse_args()

    for exp in EXPERIMENTS:
        cfg = dict(exp)
        if args.epochs:
            cfg["epochs"] = args.epochs
        if args.subset:
            cfg["subset"] = args.subset
        run_experiment(cfg)
    build_report()


if __name__ == "__main__":
    main()
