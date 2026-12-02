"""Read side of the API: the JSONL files the pipeline appends to.

Deliberately file-backed.  Introducing a database is the natural next step, but
it should be a decision about deployment, not something the prototype forces.
The interface below is the seam: swap ``JsonlStore`` for a ``PostgresStore`` and
``server.py`` does not change.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue          # a torn last line during an append is normal
    return rows[-limit:] if limit else rows


class JsonlStore:
    def __init__(self, output_dir: Path):
        self.root = Path(output_dir)

    def events(self, since: str = "", limit: int = 200,
               event: str = "", role: str = "") -> list[dict]:
        rows = _read_jsonl(self.root / "entrance_events.jsonl")
        if since:
            rows = [r for r in rows if str(r.get("time_local", "")) > since]
        if event:
            rows = [r for r in rows if r.get("event") == event]
        if role:
            rows = [r for r in rows if r.get("role") == role]
        return rows[-limit:]

    def sessions(self, limit: int = 100) -> list[dict]:
        return _read_jsonl(self.root / "visit_sessions.jsonl", limit)

    def occupancy(self) -> dict:
        rows = _read_jsonl(self.root / "occupancy.jsonl", 1)
        return rows[-1] if rows else {
            "inside_customers": 0, "inside_staff": 0,
            "customer_ids": [], "staff_ids": [], "recording": False,
        }

    def counts(self, since: str = "") -> dict[str, Any]:
        rows = self.events(since=since, limit=10 ** 9)
        entries = [r for r in rows if r.get("event") == "entry"]
        exits = [r for r in rows if r.get("event") == "exit"]
        return {
            "since": since,
            "entries": len(entries),
            "exits": len(exits),
            "customer_entries": sum(1 for r in entries if r.get("role") == "customer"),
            "staff_entries": sum(1 for r in entries if r.get("role") == "staff"),
            "unmatched_exits": sum(1 for r in exits if r.get("unmatched")),
            "unique_visitors": len({r.get("global_id") for r in entries
                                    if r.get("role") != "staff"}),
        }

    def snapshot_path(self, name: str) -> Path | None:
        """Resolve a snapshot filename, refusing anything outside the tree."""
        root = (self.root / "snapshots").resolve()
        candidate = (root / name).resolve()
        if root not in candidate.parents and candidate != root:
            return None
        return candidate if candidate.is_file() else None
