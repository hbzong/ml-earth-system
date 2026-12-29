"""Train a neural forecaster (UNet or GNN) from a YAML config.

Usage:
    python train.py --config configs/unet.yaml   (from this folder)
"""

from __future__ import annotations

import argparse

from earthml.config import load_config, setup_logging
from earthml.pipelines import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="Path to a YAML config")
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt")
    args = parser.parse_args()
    setup_logging()
    run_training(load_config(args.config), resume=args.resume)


if __name__ == "__main__":
    main()
