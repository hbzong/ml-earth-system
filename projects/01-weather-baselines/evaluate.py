"""Evaluate forecasters and write results/scorecard.md plus figures.

Usage:
    python evaluate.py --config configs/baselines.yaml   (from this folder)
"""

from __future__ import annotations

import argparse

from earthml.config import load_config, setup_logging
from earthml.pipelines import run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="Path to a YAML config")
    args = parser.parse_args()
    setup_logging()
    run_evaluation(load_config(args.config))


if __name__ == "__main__":
    main()
