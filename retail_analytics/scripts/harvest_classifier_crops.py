#!/usr/bin/env python3
"""Pull fresh customer/staff crops out of recorded video, for the browser
labeller (scripts/run_labeler.py) to sort into customer/staff/bad_crop.

    python scripts/harvest_classifier_crops.py --video session.mp4
    python scripts/harvest_classifier_crops.py --sessions-dir runs/live/sessions

Only crops that pass the SAME quality gate the live classifier uses are saved
(RoleTracker.assess) -- the same population it would have scored, not an
arbitrary sample of frames. No classification happens here; a human labels
these afterwards.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retail_analytics.config import load_config
from retail_analytics.dataset.harvest_crops import harvest_crops, harvest_directory
from retail_analytics.logging_setup import setup


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--sessions-dir", type=Path, default=None,
                        help="Harvest every recording found under this directory")
    parser.add_argument("--output", type=Path, default=None,
                        help="Default: data/rtsp_dataset_from_recordings")
    parser.add_argument("--camera", default=None, help="Default: camera.name from the config")
    parser.add_argument("--max-seconds", type=float, default=0.0)
    args = parser.parse_args()

    config = load_config(args.config)
    setup("INFO")
    output = args.output or config.resolve("data/rtsp_dataset_from_recordings")
    camera = args.camera or config.camera.name

    if args.video:
        results = [harvest_crops(config, args.video, output, camera, max_seconds=args.max_seconds)]
    elif args.sessions_dir:
        results = harvest_directory(config, args.sessions_dir, output, camera,
                                    max_seconds=args.max_seconds)
    else:
        parser.error("pass --video FILE or --sessions-dir DIR")
        return 2

    print(json.dumps(results, indent=2))
    total = sum(r["crops_saved"] for r in results)
    print(f"\n{total} crop(s) saved -> {output}\n"
          f"next: python scripts/run_labeler.py --source {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
