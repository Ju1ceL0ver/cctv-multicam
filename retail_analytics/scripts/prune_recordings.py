#!/usr/bin/env python3
"""Enforce the recording retention limits right now.

    python scripts/prune_recordings.py

Runs automatically every few minutes while the live pipeline is running, and
again here for a standalone or nightly run -- useful right after lowering
retention_max_gigabytes, or as a health check ("is anything about to fill the
disk").
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retail_analytics.config import load_config
from retail_analytics.logging_setup import setup
from retail_analytics.recording.retention import prune_recordings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-days", type=int, default=None)
    parser.add_argument("--max-gigabytes", type=float, default=None)
    args = parser.parse_args()

    setup("INFO")
    config = load_config(args.config)
    if args.max_days is not None:
        config.recording.retention_max_days = args.max_days
    if args.max_gigabytes is not None:
        config.recording.retention_max_gigabytes = args.max_gigabytes
    output_dir = args.output_dir or config.output_root

    result = prune_recordings(output_dir, config.recording)
    print(json.dumps(result, indent=2) if result else
          "retention is disabled (both limits are 0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
