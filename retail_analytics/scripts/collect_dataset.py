#!/usr/bin/env python3
"""Collect person crops from the cameras for labelling.

    python scripts/collect_dataset.py --cameras cam1 cam2
    python scripts/collect_dataset.py --interval 5 --duration 3600
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retail_analytics.config import load_config
from retail_analytics.dataset import CollectorConfig, collect
from retail_analytics.logging_setup import setup


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--cameras", nargs="+", default=None,
                        help="Camera names; each needs RA_CAM_<NAME>_IP / _PASSWORD in .env")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--interval", type=float, default=None)
    parser.add_argument("--start-hour", type=int, default=None)
    parser.add_argument("--end-hour", type=int, default=None)
    parser.add_argument("--duration", type=float, default=0.0)
    args = parser.parse_args()

    app_config = load_config(args.config)
    setup("INFO", app_config.output_root / "logs", "collector")

    collector = CollectorConfig()
    if args.output_dir:
        collector.output_dir = args.output_dir
    if args.interval:
        collector.interval_seconds = args.interval
    if args.start_hour is not None:
        collector.start_hour = args.start_hour
    if args.end_hour is not None:
        collector.end_hour = args.end_hour

    names = args.cameras or [app_config.camera.name]
    cameras = {}
    for name in names:
        import copy
        camera = copy.deepcopy(app_config.camera)
        camera.name = name
        import os
        camera.ip = os.environ.get(f"RA_CAM_{name.upper()}_IP", camera.ip)
        camera.user = os.environ.get(f"RA_CAM_{name.upper()}_USER", camera.user)
        camera.password = os.environ.get(f"RA_CAM_{name.upper()}_PASSWORD", "")
        cameras[name] = camera.rtsp_url()

    collect(app_config, collector, cameras, args.duration)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
