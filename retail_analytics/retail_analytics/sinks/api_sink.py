"""Outbound HTTP push -- the integration stub.

This is deliberately a stub in ONE respect only: the endpoint and payload schema
are placeholders to be agreed with whoever consumes the data.  Everything around
that is production shaped, because those are the parts that are painful to add
later:

* events are batched and pushed from a background thread, so a slow or dead
  endpoint can never stall the analytics loop;
* failed batches are spooled to disk as JSONL and retried on the next flush and
  on the next process start, so a network outage does not lose a day of events;
* every payload carries an ``event_id``, which lets the receiver deduplicate
  when a retry succeeds after the original actually landed.

Swap ``_post`` for the real transport (REST, MQTT, Kafka, a message bus) and the
rest keeps working.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread

from .base import BaseSink

LOGGER = logging.getLogger(__name__)

try:
    import requests
except ImportError:
    requests = None


class ApiSink(BaseSink):
    def __init__(self, config, spool_root: Path):
        self.config = config
        self.spool_dir = spool_root / config.spool_dir
        if config.push_enabled:
            self.spool_dir.mkdir(parents=True, exist_ok=True)
        self.token = os.environ.get(config.push_token_env, "")
        self.queue: Queue = Queue()
        self.sent = 0
        self.failed = 0
        self.spooled = 0
        self._stop = Event()
        self._thread = Thread(target=self._run, name="api-push", daemon=True)
        if config.push_enabled and requests is None:
            LOGGER.error("api push enabled but 'requests' is not installed; spooling only")
        self._thread.start()
        if config.push_enabled:
            LOGGER.info("api sink -> %s (spool=%s)", config.push_url, self.spool_dir)
        else:
            # Spooling in stub mode would leak disk forever: nothing ever drains
            # it, and the JSONL sink already holds every event.
            LOGGER.info("api push disabled; events go to CSV/JSONL only")

    # ---- envelope -------------------------------------------------------
    def _envelope(self, kind: str, payload: dict) -> dict:
        return {
            "schema": "retail-analytics/v1",
            "site_id": self.config.site_id,
            "kind": kind,                      # entrance_event | visit_session | occupancy
            "sent_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "data": payload,
        }

    def on_event(self, event) -> None:
        self._submit("entrance_event", event.to_row())

    def on_session(self, session) -> None:
        self._submit("visit_session", session.to_row())

    def on_occupancy(self, snapshot) -> None:
        self._submit("occupancy", snapshot.to_dict())

    def _submit(self, kind: str, payload: dict) -> None:
        if not self.config.push_enabled:
            return          # see the constructor: no endpoint means no spool
        self.queue.put(self._envelope(kind, payload))

    # ---- transport ------------------------------------------------------
    def _post(self, batch: list[dict]) -> bool:
        """Replace this with the real integration."""
        if not self.config.push_enabled:
            return False                        # stub mode: everything spools
        if requests is None:
            return False
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        delay = 0.5
        for attempt in range(max(1, self.config.push_max_retries)):
            try:
                response = requests.post(self.config.push_url, json={"items": batch},
                                         headers=headers,
                                         timeout=self.config.push_timeout_seconds)
                if 200 <= response.status_code < 300:
                    return True
                # 4xx will not fix itself; spool it and stop burning time.
                if 400 <= response.status_code < 500:
                    LOGGER.error("api push rejected %s: %s", response.status_code,
                                 response.text[:200])
                    return False
                LOGGER.warning("api push %s (attempt %d)", response.status_code, attempt + 1)
            except Exception as error:
                LOGGER.warning("api push failed (attempt %d): %s", attempt + 1, error)
            if self._stop.wait(delay):
                return False
            delay = min(delay * 2, 10.0)
        return False

    def _spool(self, batch: list[dict]) -> None:
        path = self.spool_dir / f"{datetime.now():%Y%m%d}.jsonl"
        try:
            self.spool_dir.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                for item in batch:
                    handle.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")
            self.spooled += len(batch)
        except Exception as error:
            LOGGER.error("spool write failed: %s", error)

    def _replay_spool(self) -> None:
        """Try to drain previously spooled batches; stop at the first failure."""
        if not self.config.push_enabled or not self.spool_dir.is_dir():
            return
        for path in sorted(self.spool_dir.glob("*.jsonl")):
            try:
                items = [json.loads(line) for line in
                         path.read_text(encoding="utf-8").splitlines() if line.strip()]
            except Exception as error:
                LOGGER.error("spool read failed (%s): %s", path.name, error)
                continue
            if not items:
                path.unlink(missing_ok=True)
                continue
            size = self.config.push_batch_size
            remaining = list(items)
            while remaining:
                head, remaining = remaining[:size], remaining[size:]
                if not self._post(head):
                    remaining = head + remaining
                    break
            if remaining:
                path.write_text("\n".join(json.dumps(i, ensure_ascii=False, default=str)
                                          for i in remaining) + "\n", encoding="utf-8")
                return                          # endpoint is still down; try later
            path.unlink(missing_ok=True)
            LOGGER.info("replayed spool %s (%d items)", path.name, len(items))

    def _collect_batch(self) -> list[dict]:
        """Up to push_batch_size items, waiting at most push_flush_seconds."""
        batch: list[dict] = []
        deadline = time.monotonic() + self.config.push_flush_seconds
        while len(batch) < self.config.push_batch_size:
            timeout = deadline - time.monotonic()
            if timeout <= 0:
                break
            try:
                batch.append(self.queue.get(timeout=timeout))
            except Empty:
                break
        return batch

    def _run(self) -> None:
        # The replay check belongs on the outer loop, not in the "queue was
        # empty" branch: while the pipeline is producing events that branch is
        # never reached, so a spool built up during an outage would never drain.
        last_replay = -1e9
        while not self._stop.is_set() or not self.queue.empty():
            if time.monotonic() - last_replay > self.config.push_replay_seconds:
                self._replay_spool()          # backlog first, so order is kept
                last_replay = time.monotonic()
            batch = self._collect_batch()
            if not batch:
                continue
            if self._post(batch):
                self.sent += len(batch)
            else:
                self.failed += len(batch)
                self._spool(batch)
        self._replay_spool()                  # one last attempt on the way out

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=30)
        LOGGER.info("api sink: sent=%d failed=%d spooled=%d",
                    self.sent, self.failed, self.spooled)
