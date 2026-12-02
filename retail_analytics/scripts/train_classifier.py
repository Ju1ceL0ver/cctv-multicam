#!/usr/bin/env python3
"""Train the staff/customer classifier with a leak-free, group-aware split.

    python scripts/train_classifier.py --dataset data/demo_cctv --epochs 15
    python scripts/train_classifier.py --holdout-groups cam1/2026-08-07 cam2/2026-08-07

The old training script split individual crops at random.  Because crops come
from consecutive frames of the same person, that put the same person in train
and test and reported ~97% accuracy for a model that scored everybody as
"not staff" in production.  This script splits by capture session instead, so
the number it prints is one you can act on.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retail_analytics.config import REPO_ROOT
from retail_analytics.logging_setup import setup
from retail_analytics.training.train import TrainConfig, train


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=None, help="Root with customer/ and staff/ subdirs")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--test-size", type=float, default=None)
    parser.add_argument("--holdout-groups", nargs="+", default=None,
                        help='Explicit test groups, e.g. "cam1/2026-08-07"')
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    config = TrainConfig()
    for name, value in (("dataset_root", args.dataset), ("output_dir", args.output_dir),
                        ("epochs", args.epochs), ("batch_size", args.batch_size),
                        ("num_workers", args.num_workers), ("image_size", args.image_size),
                        ("test_size", args.test_size), ("seed", args.seed)):
        if value is not None:
            setattr(config, name, value)
    if args.holdout_groups:
        config.holdout_groups = tuple(args.holdout_groups)

    setup("INFO", REPO_ROOT / "runs" / "logs", "train")
    train(config, REPO_ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
