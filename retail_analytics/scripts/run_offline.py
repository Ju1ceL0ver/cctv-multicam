#!/usr/bin/env python3
"""Offline segmentation over recordings.

    python scripts/run_offline.py --sessions              # every visit recording
    python scripts/run_offline.py --video clip.avi        # one file
    python scripts/run_offline.py --sessions --no-video   # JSON only, much faster
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retail_analytics.config import load_config
from retail_analytics.logging_setup import setup
from retail_analytics.offline import segment_sessions, segment_video


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--sessions", action="store_true",
                        help="Process every visit recording produced by the live pipeline")
    parser.add_argument("--sessions-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--door-roi", action="store_true",
                        help="Restrict to the door ROI instead of the full frame")
    parser.add_argument("--max-seconds", type=float, default=0.0)
    parser.add_argument("--no-video", action="store_true", help="Write JSON only")
    parser.add_argument("--reprocess", action="store_true", help="Redo already-processed files")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = args.output_dir or (config.output_root / "offline")
    setup(args.log_level, output_dir / "logs", "offline")

    options = {"full_frame": not args.door_roi, "max_seconds": args.max_seconds,
               "write_video": not args.no_video}
    if args.video:
        summaries = [segment_video(config, args.video, output_dir, **options)]
    elif args.sessions:
        summaries = segment_sessions(config, args.sessions_dir, output_dir,
                                     skip_existing=not args.reprocess, **options)
    else:
        parser.error("pass --video FILE or --sessions")
        return 2

    print(json.dumps([{k: v for k, v in s.items() if k != "people"} for s in summaries], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
