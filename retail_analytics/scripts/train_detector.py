#!/usr/bin/env python3
"""Fine-tune a small YOLO detector on the hand-annotated dataset.

    python scripts/train_detector.py
    python scripts/train_detector.py --base-model yolo26n.pt --epochs 150

Starts from a nano/small pretrained checkpoint (fast enough to eventually run
on full frames, not just the door ROI) and fine-tunes it on
data/detector_dataset (produced by scripts/export_annotations.py). Ultralytics
handles the training loop itself; this script only sets CCTV-appropriate
defaults and reports where the result landed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retail_analytics.annotate.train_detector import DetectorTrainConfig, train
from retail_analytics.config import REPO_ROOT
from retail_analytics.logging_setup import setup


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=None, help="Path to data.yaml")
    parser.add_argument("--base-model", default=None,
                        help="Any Ultralytics checkpoint name/path, e.g. yolo26n.pt, "
                             "yolo11n.pt, yolov8n.pt")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--device", default=None, help='e.g. "0" or "cpu"')
    args = parser.parse_args()

    config = DetectorTrainConfig()
    for name, value in (("dataset_yaml", args.dataset), ("base_model", args.base_model),
                        ("output_dir", args.output_dir), ("run_name", args.run_name),
                        ("epochs", args.epochs), ("imgsz", args.imgsz),
                        ("batch", args.batch), ("device", args.device)):
        if value is not None:
            setattr(config, name, value)

    setup("INFO", REPO_ROOT / "runs" / "logs", "train_detector")
    result = train(config, REPO_ROOT)
    print(json.dumps(result, indent=2))
    print(f"\nto use it live, set detector.weights: {result['best_checkpoint']} "
          f"in configs/default.yaml (a small model may also afford --full-frame)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
