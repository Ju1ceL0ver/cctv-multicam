"""Append-only JSONL: the format the API server reads back."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from threading import Lock

from .base import BaseSink

LOGGER = logging.getLogger(__name__)


class JsonlSink(BaseSink):
    def __init__(self, output_dir: Path, config):
        self.events_path = output_dir / config.events_jsonl
        self.sessions_path = output_dir / "visit_sessions.jsonl"
        self.occupancy_path = output_dir / "occupancy.jsonl"
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()

    def _write(self, path: Path, payload: dict) -> None:
        line = json.dumps(payload, ensure_ascii=False, default=str)
        with self._lock:
            try:
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
            except Exception as error:
                LOGGER.error("JSONL write failed (%s): %s", path.name, error)

    def on_event(self, event) -> None:
        self._write(self.events_path, event.to_row())

    def on_session(self, session) -> None:
        self._write(self.sessions_path, session.to_row())

    def on_occupancy(self, snapshot) -> None:
        self._write(self.occupancy_path, snapshot.to_dict())
