#!/usr/bin/env python3
"""Browser labelling tool: customer / staff / bad crop.

    python scripts/run_labeler.py --source data/rtsp_dataset --output data/demo_cctv
    # then open http://127.0.0.1:8000 and press 1 / 2 / 3 / u
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retail_analytics.config import load_config
from retail_analytics.dataset.labeler import create_app
from retail_analytics.logging_setup import setup


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=Path("data/rtsp_dataset"))
    parser.add_argument("--output", type=Path, default=Path("data/demo_cctv"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--password", default="", help="Require ?password=... when serving remotely")
    args = parser.parse_args()

    setup("INFO")
    config = load_config()
    app = create_app(config.resolve(args.source), config.resolve(args.output), args.password)
    print(f"labeller on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
