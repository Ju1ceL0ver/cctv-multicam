"""CSV output with header-drift protection.

The original ``ensure_csv`` skipped writing a header whenever the file already
had content.  When the column list later grew, rows were written in the new
order under the old header, silently shifting every value one column to the
left.  Here a mismatch rotates the old file aside instead.
"""

from __future__ import annotations

import csv
import logging
import os
import time
from datetime import datetime
from pathlib import Path

from ..types import EVENT_FIELDS, SESSION_FIELDS, TRACK_FIELDS
from .base import BaseSink

LOGGER = logging.getLogger(__name__)


def ensure_header(path: Path, headers: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        with path.open("r", newline="", encoding="utf-8") as handle:
            existing = next(csv.reader(handle), [])
        if existing == headers:
            return
        rotated = path.with_name(f"{path.stem}.{datetime.now():%Y%m%d_%H%M%S}.old{path.suffix}")
        path.rename(rotated)
        LOGGER.warning("%s had a different header; rotated to %s", path.name, rotated.name)
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=headers).writeheader()


def append_row(path: Path, headers: list[str], row: dict, retries: int = 5) -> bool:
    """Append one row, retrying while the file is locked.

    On Windows an open Excel window holds an exclusive lock on the CSV, so a
    single attempt would end a multi-hour run.
    """
    for attempt in range(retries):
        try:
            with path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=headers, extrasaction="ignore")
                writer.writerow(row)
                handle.flush()
                os.fsync(handle.fileno())
            return True
        except PermissionError:
            time.sleep(0.2 * (attempt + 1))
        except Exception as error:
            LOGGER.error("CSV write failed (%s): %s", path.name, error)
            return False
    LOGGER.error("CSV locked (%s), row not written: %s", path.name, row)
    return False


class CsvSink(BaseSink):
    def __init__(self, output_dir: Path, config):
        self.events = output_dir / config.events_csv
        self.sessions = output_dir / config.sessions_csv
        self.tracks = output_dir / config.tracks_csv
        ensure_header(self.events, EVENT_FIELDS)
        ensure_header(self.sessions, SESSION_FIELDS)
        ensure_header(self.tracks, TRACK_FIELDS)

    def on_event(self, event) -> None:
        append_row(self.events, EVENT_FIELDS, event.to_row())

    def on_session(self, session) -> None:
        append_row(self.sessions, SESSION_FIELDS, session.to_row())

    def write_tracks(self, rows: list[dict]) -> None:
        for row in rows:
            append_row(self.tracks, TRACK_FIELDS, row)
