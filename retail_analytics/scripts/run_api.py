#!/usr/bin/env python3
"""Serve the read API over the pipeline output.

    python scripts/run_api.py --port 8080
    curl http://127.0.0.1:8080/api/v1/occupancy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retail_analytics.config import load_config
from retail_analytics.logging_setup import setup


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.host:
        config.api.serve_host = args.host
    if args.port:
        config.api.serve_port = args.port
    if args.output_dir:
        config.output.root = str(args.output_dir)
    setup("INFO")

    from retail_analytics.api.server import serve
    serve(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
