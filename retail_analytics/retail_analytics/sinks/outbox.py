"""On-disk record of every card the CRM was (or would have been) given.

This is the audit trail. It holds **exactly what goes over the wire and nothing
else**: the multipart fields as JSON, plus the two JPEGs that were attached.
No raw video, no frames for events that were filtered out, no second copy of
anything.

Disk discipline, in order of how much they save:

* Session recordings are ~3 GB per recorded hour, so test mode turns recording
  off entirely. The outbox never contains video.
* The JPEGs are **hard-linked** from the snapshot store rather than copied, so
  keeping both trees costs one copy of the bytes, not two. On a filesystem that
  refuses the link (a different volume) it falls back to copying and says so.
* Retention prunes by age, by card count and by total size, oldest first, every
  time it runs. Whatever the limits are, the outbox stays under them.

Layout::

    crm_outbox/
    ├── cards.jsonl                         one line per card, newest last
    ├── index.html                          open in a browser
    └── 20260827/
        ├── 212404_580_entry_guest_id2.json         the exact multipart fields
        ├── 212404_580_entry_guest_id2_photo.jpg
        └── 212404_580_entry_guest_id2_crop.jpg
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock

LOGGER = logging.getLogger(__name__)

INDEX_LIMIT = 300           # cards rendered in index.html, newest first

INDEX_TEMPLATE = """<!doctype html><meta charset="utf-8"><title>CRM outbox</title>
<style>
:root{color-scheme:dark}
body{margin:0;background:#14161a;color:#e8eaed;font:15px system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:22px}
h1{font-size:20px;margin:0 0 4px}
.sub{color:#9aa0a6;font-size:13px;margin-bottom:20px}
.card{background:#1d2026;border-radius:10px;padding:14px;margin-bottom:14px;
      display:grid;grid-template-columns:300px 1fr auto;gap:16px;align-items:start}
.card img{width:100%;border-radius:6px;background:#000;display:block}
table{border-collapse:collapse;font-size:14px}
td{padding:3px 14px 3px 0;vertical-align:top}
td.k{color:#9aa0a6;white-space:nowrap}
.employee{color:#4da3ff;font-weight:600}.guest{color:#4ade80;font-weight:600}
.st{font-size:12px;padding:3px 10px;border-radius:20px;white-space:nowrap}
.sent{background:#14532d;color:#86efac}.dry_run{background:#3b3358;color:#c4b5fd}
.failed{background:#5c1d1d;color:#fca5a5}.spooled{background:#5c4813;color:#fde68a}
.crop{max-width:130px;margin-top:10px;border-radius:6px}
.empty{color:#9aa0a6;padding:50px 0;text-align:center}
code{background:#2a2e35;border-radius:4px;padding:1px 6px}
</style>
<main>
<h1>CRM outbox &mdash; @@MODE@@</h1>
<div class="sub">@@SUMMARY@@</div>
@@BODY@@
</main>"""


def _human(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit in ("B", "KB") else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


class CardOutbox:
    def __init__(self, config, root: Path):
        self.config = config
        self.root = Path(root) / config.dir
        self.root.mkdir(parents=True, exist_ok=True)
        self.ledger = self.root / "cards.jsonl"
        self._lock = Lock()
        self.written = 0
        self.linked = 0
        self.copied = 0
        self.pruned = 0
        self._since_index = 0

    # ---- writing --------------------------------------------------------
    def _attach(self, source: Path, target: Path) -> bool:
        """Hard-link if we can; copy only as a fallback."""
        try:
            if target.exists():
                target.unlink()
            if self.config.link_instead_of_copy:
                try:
                    os.link(source, target)
                    self.linked += 1
                    return True
                except OSError as error:
                    if self.copied == 0:
                        LOGGER.info("outbox: cannot hard-link (%s); copying instead", error)
            shutil.copy2(source, target)
            self.copied += 1
            return True
        except Exception as error:
            LOGGER.error("outbox: could not attach %s: %s", source.name, error)
            return False

    def stem_for(self, card, moment: datetime) -> str:
        role = card.fields.get("role", "unknown")
        event = card.fields.get("event", "event")
        return (f"{moment:%H%M%S}_{moment.microsecond // 1000:03d}"
                f"_{event}_{role}_id{card.event_id[:8] or 'x'}")

    def write(self, card, photo: Path | None, crop: Path | None,
              status: str, error: str = "") -> Path | None:
        """Record one card. Returns the path of its JSON, for later updates."""
        if not self.config.enabled:
            return None
        moment = datetime.now().astimezone()
        day = self.root / f"{moment:%Y%m%d}"
        try:
            day.mkdir(parents=True, exist_ok=True)
        except Exception as error_:
            LOGGER.error("outbox: cannot create %s: %s", day, error_)
            return None
        stem = self.stem_for(card, moment)

        attached = {}
        for name, source, want in (("photo", photo, self.config.save_photo),
                                   ("crop", crop, self.config.save_crop)):
            if source is None or not want:
                continue
            target = day / f"{stem}_{name}{source.suffix or '.jpg'}"
            if self._attach(source, target):
                attached[name] = target.name

        record = {
            "written_at": moment.isoformat(timespec="milliseconds"),
            "status": status,
            "event_id": card.event_id,
            "endpoint": getattr(card, "endpoint", ""),
            # Exactly the multipart form fields, verbatim.
            "fields": dict(card.fields),
            "files": attached,
            "source_photo": str(photo) if photo else "",
            "source_crop": str(crop) if crop else "",
            "error": error,
        }
        json_path = day / f"{stem}.json"
        try:
            if self.config.save_payload:
                json_path.write_text(json.dumps(record, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
            with self._lock:
                with self.ledger.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({**record, "dir": day.name, "stem": stem},
                                            ensure_ascii=False) + "\n")
            self.written += 1
        except Exception as error_:
            LOGGER.error("outbox: write failed: %s", error_)
            return None

        self._since_index += 1
        if self._since_index >= 10:
            self.write_index()
        self.prune()
        return json_path

    def update_status(self, json_path: Path | None, status: str, error: str = "",
                      response: dict | None = None) -> None:
        """A card that spooled and later went through gets its record corrected."""
        if json_path is None:
            return
        event_id = ""
        if self.config.save_payload:
            try:
                record = json.loads(json_path.read_text(encoding="utf-8"))
                event_id = record.get("event_id", "")
                record["status"] = status
                record["error"] = error
                if response:
                    record["response"] = response
                json_path.write_text(json.dumps(record, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
            except Exception as error_:
                LOGGER.debug("outbox: status update failed: %s", error_)
        # The ledger line was written before the POST, so it still says
        # "pending".  Append a correction rather than rewriting a growing file;
        # read_ledger collapses these onto the original row.
        if event_id:
            try:
                with self._lock:
                    with self.ledger.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps({"status_update": True, "event_id": event_id,
                                                 "status": status, "error": error},
                                                ensure_ascii=False) + "\n")
            except Exception as error_:
                LOGGER.debug("outbox: ledger update failed: %s", error_)

    # ---- retention ------------------------------------------------------
    def _days(self) -> list[Path]:
        return sorted((p for p in self.root.iterdir()
                       if p.is_dir() and p.name.isdigit()), key=lambda p: p.name)

    def size_bytes(self) -> int:
        total = 0
        for day in self._days():
            for path in day.iterdir():
                try:
                    total += path.stat().st_size
                except OSError:
                    pass
        return total

    def card_count(self) -> int:
        return sum(1 for day in self._days() for path in day.glob("*.json"))

    def prune(self) -> int:
        """Drop the oldest days until every limit is satisfied."""
        config = self.config
        removed = 0
        days = self._days()

        if config.max_days > 0:
            cutoff = (datetime.now() - timedelta(days=config.max_days)).strftime("%Y%m%d")
            for day in list(days):
                if day.name < cutoff:
                    removed += self._drop(day)
                    days.remove(day)

        # Count and size are checked after age, and always oldest-first, so the
        # newest cards are the ones that survive.
        if config.max_cards > 0:
            while len(days) > 1 and self.card_count() > config.max_cards:
                removed += self._drop(days.pop(0))

        if config.max_megabytes > 0:
            limit = config.max_megabytes * 1024 * 1024
            while len(days) > 1 and self.size_bytes() > limit:
                removed += self._drop(days.pop(0))

        if removed:
            self.pruned += removed
            LOGGER.info("outbox: pruned %d old file(s), now %s in %d card(s)",
                        removed, _human(self.size_bytes()), self.card_count())
        return removed

    def _drop(self, day: Path) -> int:
        count = sum(1 for _ in day.iterdir())
        shutil.rmtree(day, ignore_errors=True)
        return count

    # ---- browsing -------------------------------------------------------
    def read_ledger(self, limit: int | None = None) -> list[dict]:
        """Cards in write order, each carrying its most recent status."""
        if not self.ledger.exists():
            return []
        rows: list[dict] = []
        index: dict[str, dict] = {}
        for line in self.ledger.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("status_update"):
                target = index.get(entry.get("event_id", ""))
                if target is not None:
                    target["status"] = entry.get("status", target.get("status"))
                    target["error"] = entry.get("error", "")
                continue
            rows.append(entry)
            if entry.get("event_id"):
                index[entry["event_id"]] = entry
        return rows[-limit:] if limit else rows

    def summary(self) -> dict:
        rows = self.read_ledger()
        by_status: dict[str, int] = {}
        for row in rows:
            by_status[row.get("status", "?")] = by_status.get(row.get("status", "?"), 0) + 1
        return {"cards": len(rows), "by_status": by_status,
                "bytes": self.size_bytes(), "size": _human(self.size_bytes()),
                "path": str(self.root)}

    def write_index(self, mode: str = "") -> None:
        if not self.config.enabled:
            return
        self._since_index = 0
        rows = list(reversed(self.read_ledger()))[:INDEX_LIMIT]
        summary = self.summary()
        counts = "  ".join(f"{k}={v}" for k, v in sorted(summary["by_status"].items()))
        header = (f"{summary['cards']} card(s) &middot; {summary['size']} on disk &middot; "
                  f"{counts or 'nothing yet'}<br>{summary['path']}")

        blocks = []
        for row in rows:
            fields = row.get("fields", {})
            files = row.get("files", {})
            day = row.get("dir", "")
            photo = f'<img src="{day}/{files["photo"]}">' if files.get("photo") else "<em>no photo</em>"
            crop = (f'<img class="crop" src="{day}/{files["crop"]}">'
                    if files.get("crop") else "")
            rows_html = "".join(
                f'<tr><td class="k">{key}</td><td>{value}</td></tr>'
                for key, value in fields.items())
            error = (f'<tr><td class="k">error</td><td>{row.get("error")}</td></tr>'
                     if row.get("error") else "")
            status = row.get("status", "?")
            blocks.append(
                f'<div class="card"><div>{photo}</div>'
                f'<div><table>{rows_html}{error}'
                f'<tr><td class="k">written</td><td>{row.get("written_at","")}</td></tr>'
                f'</table>{crop}</div>'
                f'<div><span class="st {status}">{status}</span></div></div>')

        body = "".join(blocks) or (
            '<div class="empty">Nothing collected yet. Run the pipeline with '
            '<code>--test-mode</code>.</div>')
        page = (INDEX_TEMPLATE
                .replace("@@MODE@@", mode or "collected cards")
                .replace("@@SUMMARY@@", header)
                .replace("@@BODY@@", body))
        try:
            (self.root / "index.html").write_text(page, encoding="utf-8")
        except Exception as error:
            # Worth a warning: a silent failure here hides the whole audit view.
            LOGGER.warning("outbox: index write failed: %s", error)
