#!/usr/bin/env python3
"""Prove that in/out counting survives a broken tracker.

Runs the same clip twice: once normally, once with every track handed a brand-new
identity every N frames -- far worse than any real tracker behaves. The entry and
exit counts should be identical. If they are not, counting still depends on
identity somewhere, and that is a bug.

    python scripts/verify_counting.py --source clip.avi
    python scripts/verify_counting.py --source clip.avi --scramble 3 --max-frames 2000
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def run(source: str, output: Path, scramble: int, extra: list[str]) -> list[dict]:
    shutil.rmtree(output, ignore_errors=True)
    command = [sys.executable, str(REPO / "scripts" / "run_live.py"),
               "--source", source, "--output-dir", str(output),
               "--record", "off", "--snapshots", "off", "--log-level", "WARNING", *extra]
    if scramble:
        command += ["--scramble-ids", str(scramble)]
    result = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout[-2000:], result.stderr[-2000:])
        raise SystemExit(f"run failed ({result.returncode})")
    events = output / "entrance_events.csv"
    if not events.exists():
        return []
    return list(csv.DictReader(events.open(encoding="utf-8")))


def tally(rows: list[dict]) -> Counter:
    return Counter(row["event"] for row in rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="Video file to replay")
    parser.add_argument("--scramble", type=int, default=5,
                        help="Force a new identity every N frames (default 5)")
    parser.add_argument("--output-dir", type=Path, default=REPO / "runs" / "verify")
    parser.add_argument("--skip-frames", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    extra = ["--imgsz", str(args.imgsz)]
    if args.skip_frames:
        extra += ["--skip-frames", str(args.skip_frames)]
    if args.max_frames:
        extra += ["--max-frames", str(args.max_frames)]

    print(f"clip: {args.source}")
    print("\n1/2  normal tracking ...")
    baseline = run(args.source, args.output_dir / "normal", 0, extra)
    print(f"     {dict(tally(baseline))}   "
          f"{len({r['global_id'] for r in baseline})} distinct identities")

    print(f"\n2/2  identity destroyed (new id every {args.scramble} frames) ...")
    scrambled = run(args.source, args.output_dir / "scrambled", args.scramble, extra)
    print(f"     {dict(tally(scrambled))}   "
          f"{len({r['global_id'] for r in scrambled})} distinct identities")

    left, right = tally(baseline), tally(scrambled)
    print("\n" + "-" * 58)
    ok = True
    for event in ("entry", "exit"):
        same = left[event] == right[event]
        ok &= same
        print(f"  {event:<6} normal={left[event]:<4} scrambled={right[event]:<4} "
              f"{'OK' if same else 'DIFFERS'}")
    print("-" * 58)
    if ok:
        print("\nCounting is independent of identity: the counts match.")
    else:
        print("\nCounts differ: something in the counting path still depends on "
              "the tracker holding identity.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
