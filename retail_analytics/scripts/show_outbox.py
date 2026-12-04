#!/usr/bin/env python3
"""Show what the CRM outbox collected, and what it costs on disk.

    python scripts/show_outbox.py                    # summary
    python scripts/show_outbox.py --list             # every card
    python scripts/show_outbox.py --status failed    # only the ones that did not land
    python scripts/show_outbox.py --prune            # apply retention now
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retail_analytics.config import load_config
from retail_analytics.logging_setup import setup
from retail_analytics.sinks.outbox import CardOutbox, _human


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--list", action="store_true", help="Print every card")
    parser.add_argument("--status", default="", help="Filter: dry_run, sent, failed, spooled")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--prune", action="store_true", help="Apply retention now")
    args = parser.parse_args()

    setup("INFO")
    config = load_config(args.config)
    root = args.output_dir or config.output_root
    outbox = CardOutbox(config.crm.outbox, root)

    if args.prune:
        removed = outbox.prune()
        print(f"pruned {removed} file(s)")

    summary = outbox.summary()
    print(f"\noutbox   : {summary['path']}")
    print(f"cards    : {summary['cards']}")
    print(f"on disk  : {summary['size']}")
    print(f"status   : " + ("  ".join(f"{k}={v}" for k, v in sorted(summary['by_status'].items()))
                            or "nothing collected yet"))
    print(f"retention: {config.crm.outbox.max_days} days / {config.crm.outbox.max_cards} cards "
          f"/ {config.crm.outbox.max_megabytes} MB")

    # Where the disk is actually going, so bloat is obvious at a glance.
    for name, path in (("recordings", root / "sessions"), ("snapshots", root / "snapshots"),
                       ("outbox", outbox.root), ("crm spool", root / config.crm.spool_dir)):
        if not path.exists():
            continue
        total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        print(f"  {name:<11} {_human(total):>10}   {path}")

    rows = outbox.read_ledger()
    if args.status:
        rows = [r for r in rows if r.get("status") == args.status]
    if args.list or args.status:
        print(f"\n{len(rows)} card(s):")
        for row in rows[-args.limit:]:
            fields = row.get("fields", {})
            files = "+".join(sorted(row.get("files", {}))) or "no images"
            print(f"  {row.get('status','?'):<8} {fields.get('time','?')}  "
                  f"{fields.get('event','?'):<7} {fields.get('role','?'):<9} "
                  f"p={fields.get('probability','?'):<7} {files}"
                  + (f"  ERROR: {row['error']}" if row.get("error") else ""))

    outbox.write_index()
    print(f"\nbrowse: {outbox.root / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
