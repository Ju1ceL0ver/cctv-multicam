#!/usr/bin/env python3
"""The annotation web app.

    python scripts/harvest_frames.py --video recording.avi
    python scripts/run_annotator.py
    # open http://127.0.0.1:5050

Every frame opens with the current detector's own suggested boxes (dashed,
amber) so the job is almost always correcting rather than drawing from
scratch. Drag an edge to fix a box, delete a false positive, draw the one it
missed, save. An intentionally empty save means "confirmed: no people here".
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retail_analytics.annotate.web import create_app
from retail_analytics.config import load_config
from retail_analytics.logging_setup import setup


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=None,
                        help="Default: data/annotate under the repo root")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5050)
    args = parser.parse_args()

    setup("WARNING")
    config = load_config(args.config)
    root = args.root or config.resolve("data/annotate")
    if not (root / "images").is_dir():
        print(f"no frames yet under {root}\nrun scripts/harvest_frames.py first")
        return 1

    app = create_app(root)
    print(f"annotator on http://{args.host}:{args.port}  (root: {root})")
    app.run(host=args.host, port=args.port, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
