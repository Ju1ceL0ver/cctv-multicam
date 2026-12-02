#!/usr/bin/env python3
"""Pull frames from a recording for manual annotation, with the current
detector's own boxes attached as a starting point.

    python scripts/harvest_frames.py --video recording.avi
    python scripts/harvest_frames.py --video recording.avi --every 10 --confidence 0.05

Frames land in data/annotate/images/<group>/, ready for scripts/run_annotator.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retail_analytics.annotate.harvest import default_group, harvest_video
from retail_analytics.config import load_config
from retail_analytics.logging_setup import setup


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None,
                        help="Default: data/annotate under the repo root")
    parser.add_argument("--group", default="", help="Default: <video stem>_<today>")
    parser.add_argument("--every", type=int, default=25,
                        help="Keep 1 frame every N (default 25: ~1/sec at 25fps)")
    parser.add_argument("--confidence", type=float, default=0.10,
                        help="Low on purpose: uncertain boxes are worth a human's judgement")
    parser.add_argument("--min-blur", type=float, default=8.0,
                        help="Skip frames below this sharpness (variance of Laplacian)")
    parser.add_argument("--max-frames", type=int, default=0, help="0 = no limit")
    args = parser.parse_args()

    config = load_config(args.config)
    setup("INFO")
    output = args.output or config.resolve("data/annotate")
    group = args.group or default_group(args.video)

    summary = harvest_video(config, args.video, output, group,
                            every_n_frames=args.every, confidence=args.confidence,
                            min_blur=args.min_blur, max_frames=args.max_frames)
    print(json.dumps(summary, indent=2))
    print(f"\nnext: python scripts/run_annotator.py --root {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
