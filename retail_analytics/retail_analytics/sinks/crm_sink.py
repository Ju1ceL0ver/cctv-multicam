"""Refloor CRM "Camera Cards" integration.

Contract: https://crm.refloor-nsk.ru/pub/docs/cam/ (``openapi.yaml``).

    POST {base_url}/pub/api/camera-cards/add/
    Authorization: Bearer <token>
    Content-Type: multipart/form-data

    tt=NSK-01  camera=cam-3  role=employee|guest
    time=2026-08-24 16:00:00  probability=0.91  event=detect
    photo=<full frame jpg>    crop=<person crop jpg>

    -> 200 {"ok": true, "data": {"id": 12, ..., "photo_url": ..., "crop_url": ...}}
    -> 4xx/5xx {"ok": false, "error": "..."}

Design notes:

* Posting happens on a background thread. A card carries two JPEGs, so a slow
  upload would otherwise stall the analytics loop for seconds at a time.
* Snapshots are encoded by another thread, so at the instant an event fires the
  JPEG may not be on disk yet. ``_wait_for_file`` gives it a moment; if it never
  appears the card is still sent, without the image, rather than dropped.
* Failures spool to disk **by reference** -- the JSON line holds the field values
  and the image paths, not the image bytes -- and are replayed on the next flush
  and on the next process start.
* Every card, sent or not, is recorded in the outbox (``sinks/outbox.py``) so
  there is an on-disk record of exactly what the CRM was given. In dry-run mode
  the outbox is the only thing that happens.
* The API has no idempotency key, so a POST that succeeds but whose response is
  lost will produce a duplicate card on retry. 4xx is therefore never retried
  (it will not fix itself), only network errors and 5xx are. Dedup on the CRM
  side by (tt, camera, time) if that matters.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread

from .base import BaseSink
from .outbox import CardOutbox

LOGGER = logging.getLogger(__name__)

try:
    import requests
except ImportError:
    requests = None

MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
        ".webp": "image/webp", ".gif": "image/gif"}


@dataclass
class Card:
    """One pending camera card."""

    fields: dict
    photo: str = ""
    crop: str = ""
    event_id: str = ""
    attempts: int = 0
    endpoint: str = ""
    record: object = None          # outbox json path, filled in on first write

    def to_json(self) -> str:
        return json.dumps({"fields": self.fields, "photo": self.photo,
                           "crop": self.crop, "event_id": self.event_id},
                          ensure_ascii=False)

    @staticmethod
    def from_json(line: str) -> "Card":
        data = json.loads(line)
        return Card(fields=data.get("fields", {}), photo=data.get("photo", ""),
                    crop=data.get("crop", ""), event_id=data.get("event_id", ""))


def card_from_event(event, config) -> Card | None:
    """Map a CrossingEvent onto the API's field names, or None if it is filtered."""
    if event.event == "entry" and not config.send_entry:
        return None
    if event.event == "exit" and not config.send_exit:
        return None
    if event.unmatched and config.skip_unmatched_exits:
        return None
    if event.role not in config.send_roles:
        return None

    role = config.role_map.get(event.role, "guest")
    # "Вероятность распознавания": how sure we are of the role we are sending,
    # not the raw staff probability -- for a guest those are opposites.
    probability = (event.staff_probability if role == "employee"
                   else 1.0 - event.staff_probability)
    fields = {
        "tt": config.tt,
        "camera": config.camera_code,
        "role": role,
        # The API accepts ISO or 'Y-m-d H:i:s'; the plain form avoids any
        # timezone-parsing ambiguity on the PHP side.
        "time": event.moment.strftime("%Y-%m-%d %H:%M:%S"),
        "probability": f"{probability:.4f}",
        "event": config.event_map.get(event.event, event.event),
    }
    return Card(fields=fields,
                photo=event.snapshot_full if config.attach_photo else "",
                crop=event.snapshot_crop if config.attach_crop else "",
                event_id=event.event_id)


class CameraCardsSink(BaseSink):
    def __init__(self, config, spool_root: Path):
        self.config = config
        self.spool_dir = Path(spool_root) / config.spool_dir
        self.spool_dir.mkdir(parents=True, exist_ok=True)
        self.outbox = CardOutbox(config.outbox, Path(spool_root))
        self.url = config.base_url.rstrip("/") + config.add_path
        self.update_url = config.base_url.rstrip("/") + config.update_path
        self.queue: Queue = Queue()
        self.sent = self.failed = self.spooled = self.skipped = 0
        self.last_error = ""
        self.last_card: dict | None = None
        self._stop = Event()

        if config.enabled and not config.token and not config.dry_run:
            LOGGER.error("CRM enabled but no token: set %s in .env or crm.token "
                         "in the config. Cards will spool, not send.", config.token_env)
        if config.enabled and requests is None:
            LOGGER.error("CRM enabled but 'requests' is not installed; cards will spool")

        self._thread = Thread(target=self._run, name="crm-push", daemon=True)
        self._thread.start()
        LOGGER.info("CRM sink -> %s (enabled=%s, dry_run=%s, tt=%s, camera=%s)",
                    self.url, config.enabled, config.dry_run, config.tt, config.camera_code)
        if config.outbox.enabled:
            LOGGER.info("CRM outbox -> %s (keep %d days / %d cards / %d MB)",
                        self.outbox.root, config.outbox.max_days,
                        config.outbox.max_cards, config.outbox.max_megabytes)

    # ---- intake ---------------------------------------------------------
    def on_event(self, event) -> None:
        card = card_from_event(event, self.config)
        if card is None:
            self.skipped += 1
            LOGGER.debug("CRM skip %s %s/%s", event.event_id, event.event, event.role)
            return
        self.queue.put(card)

    # ---- transport ------------------------------------------------------
    def _wait_for_file(self, path: str) -> Path | None:
        """Snapshots are written by another thread; give the encoder a moment."""
        if not path:
            return None
        target = Path(path)
        deadline = time.monotonic() + self.config.snapshot_wait_seconds
        while time.monotonic() < deadline:
            if target.is_file() and target.stat().st_size > 0:
                size = target.stat().st_size
                if size > self.config.max_file_bytes:
                    LOGGER.warning("CRM: %s is %.1f MB, over the %.0f MB limit; not attaching",
                                   target.name, size / 1e6, self.config.max_file_bytes / 1e6)
                    return None
                return target
            if self._stop.wait(0.1):
                break
        LOGGER.warning("CRM: snapshot never appeared: %s", path)
        return None

    def _describe(self, card: Card, photo: Path | None, crop: Path | None) -> str:
        parts = [f"{k}={v}" for k, v in card.fields.items()]
        for name, path in (("photo", photo), ("crop", crop)):
            if path is not None:
                parts.append(f"{name}={path.name} ({path.stat().st_size / 1024:.0f} KB)")
        return "  ".join(parts)

    def _post(self, card: Card) -> bool:
        photo = self._wait_for_file(card.photo)
        crop = self._wait_for_file(card.crop)
        card.endpoint = self.url
        self.last_card = dict(card.fields)
        description = self._describe(card, photo, crop)

        if self.config.dry_run:
            LOGGER.info("CRM [dry-run] POST %s  %s", self.url, description)
            card.record = self.outbox.write(card, photo, crop, "dry_run")
            return True

        blocked = ("disabled" if not self.config.enabled else
                   "requests not installed" if requests is None else
                   "no token" if not self.config.token else "")
        if blocked:
            # Record it anyway: the operator still needs to see what was produced.
            if card.record is None:
                card.record = self.outbox.write(card, photo, crop, "spooled", blocked)
            return False

        # Written once, before the attempt, so a card is never missing from the
        # audit trail just because the process died mid-POST.
        if card.record is None:
            card.record = self.outbox.write(card, photo, crop, "pending")

        handles = []
        try:
            files = {}
            for name, path in (("photo", photo), ("crop", crop)):
                if path is None:
                    continue
                handle = path.open("rb")
                handles.append(handle)
                files[name] = (path.name, handle, MIME.get(path.suffix.lower(), "image/jpeg"))

            headers = {"Authorization": f"Bearer {self.config.token}"}
            delay = self.config.retry_backoff_seconds
            for attempt in range(1, max(1, self.config.max_retries) + 1):
                for handle in handles:
                    handle.seek(0)
                try:
                    response = requests.post(
                        self.url, data=card.fields, files=files or None, headers=headers,
                        timeout=self.config.timeout_seconds, verify=self.config.verify_tls)
                except Exception as error:
                    self.last_error = str(error)
                    LOGGER.warning("CRM POST failed (attempt %d/%d): %s",
                                   attempt, self.config.max_retries, error)
                else:
                    ok, payload = self._handle_response(response, description)
                    if ok:
                        self.outbox.update_status(card.record, "sent", response=payload)
                        return True
                    # 4xx will not fix itself, and retrying a possibly-applied
                    # POST would duplicate the card.
                    if 400 <= response.status_code < 500:
                        self.outbox.update_status(card.record, "failed", self.last_error, payload)
                        return False
                if self._stop.wait(delay):
                    break
                delay = min(delay * 2, 15.0)
            self.outbox.update_status(card.record, "spooled", self.last_error)
            return False
        finally:
            for handle in handles:
                handle.close()

    def _handle_response(self, response, description: str) -> tuple[bool, dict]:
        try:
            payload = response.json()
        except Exception:
            payload = {}
        if response.status_code == 200 and payload.get("ok"):
            data = payload.get("data", {})
            LOGGER.info("CRM ok id=%s role=%s event=%s time=%s photo=%s",
                        data.get("id"), data.get("role"), data.get("event"),
                        data.get("time"), data.get("photo_url") or "-")
            return True, payload
        self.last_error = payload.get("error") or f"HTTP {response.status_code}"
        LOGGER.error("CRM rejected (%s): %s | sent: %s",
                     response.status_code, self.last_error, description)
        return False, payload

    # ---- durability -----------------------------------------------------
    def _spool(self, card: Card) -> None:
        path = self.spool_dir / f"{datetime.now():%Y%m%d}.jsonl"
        try:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(card.to_json() + "\n")
            self.spooled += 1
        except Exception as error:
            LOGGER.error("CRM spool write failed: %s", error)

    def _replay_spool(self) -> None:
        if not (self.config.enabled and self.config.token) and not self.config.dry_run:
            return
        for path in sorted(self.spool_dir.glob("*.jsonl")):
            try:
                lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
            except Exception as error:
                LOGGER.error("CRM spool read failed (%s): %s", path.name, error)
                continue
            if not lines:
                path.unlink(missing_ok=True)
                continue
            remaining = []
            for index, line in enumerate(lines):
                try:
                    card = Card.from_json(line)
                except Exception:
                    continue                       # a torn line is not worth keeping
                if remaining or not self._post(card):
                    remaining = lines[index:]      # still down; keep the rest in order
                    break
                self.sent += 1
            if remaining:
                path.write_text("\n".join(remaining) + "\n", encoding="utf-8")
                return
            path.unlink(missing_ok=True)
            LOGGER.info("CRM replayed spool %s (%d cards)", path.name, len(lines))

    def _run(self) -> None:
        last_replay = -1e9
        while not self._stop.is_set() or not self.queue.empty():
            if time.monotonic() - last_replay > self.config.replay_seconds:
                self._replay_spool()
                last_replay = time.monotonic()
            try:
                card = self.queue.get(timeout=1.0)
            except Empty:
                continue
            if self._post(card):
                self.sent += 1
            else:
                self.failed += 1
                self._spool(card)
        self._replay_spool()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=60)
        LOGGER.info("CRM sink: sent=%d failed=%d spooled=%d skipped=%d%s",
                    self.sent, self.failed, self.spooled, self.skipped,
                    f" last_error={self.last_error}" if self.last_error else "")
        if self.config.outbox.enabled:
            self.outbox.write_index("dry run (nothing sent)" if self.config.dry_run
                                    else "live")
            summary = self.outbox.summary()
            LOGGER.info("CRM outbox: %d card(s), %s on disk, %d hard-linked, %d copied -> %s",
                        summary["cards"], summary["size"], self.outbox.linked,
                        self.outbox.copied, self.outbox.root / "index.html")
