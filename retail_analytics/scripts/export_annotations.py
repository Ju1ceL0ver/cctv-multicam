#!/usr/bin/env python3
"""Assemble reviewed annotations into an Ultralytics-ready YOLO dataset.

    python scripts/export_annotations.py

Only frames that have actually been saved in the annotator count; an
untouched suggestion never leaks into training as if it were ground truth.
The split is by harvested video/group, not by frame, so training and
validation never share near-duplicate frames from the same clip.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retail_analytics.annotate.export import export_dataset
from retail_analytics.config import load_config
from retail_analytics.logging_setup import setup


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=None, help="Default: data/annotate")
    parser.add_argument("--output", type=Path, default=None, help="Default: data/detector_dataset")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy", action="store_true",
                        help="Copy files instead of hard-linking (needed across drives)")
    args = parser.parse_args()

    setup("INFO")
    config = load_config(args.config)
    root = args.root or config.resolve("data/annotate")
    output = args.output or config.resolve("data/detector_dataset")

    summary = export_dataset(root, output, val_fraction=args.val_fraction,
                             seed=args.seed, link=not args.copy)
    print(json.dumps(summary, indent=2))
    print(f"\nnext: python scripts/train_detector.py --dataset {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
