"""JPEG snapshots of the exact moment somebody crosses the door line.

Encoding a 2560x1440 JPEG takes tens of milliseconds, so it happens on a
separate thread.  Paths are allocated synchronously, which lets the event row
reference the file before it exists on disk.
"""

from __future__ import annotations

import logging
from pathlib import Path
from queue import Full, Queue
from threading import Thread

import cv2
import numpy as np

from .types import CrossingEvent

LOGGER = logging.getLogger(__name__)

HIGHLIGHT = (0, 255, 255)


def draw_label(frame: np.ndarray, text: str, x: int, y: int,
               color: tuple[int, int, int], scale: float = 0.52) -> None:
    font, thickness = cv2.FONT_HERSHEY_SIMPLEX, 2
    (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = max(0, x), max(height + baseline + 4, y)
    cv2.rectangle(frame, (x, y - height - baseline - 5), (x + width + 8, y + 3), color, -1)
    cv2.putText(frame, text, (x + 4, y - baseline), font, scale, (255, 255, 255),
                thickness, cv2.LINE_AA)


class SnapshotSaver:
    def __init__(self, config, output_dir: Path):
        self.root = output_dir / "snapshots"
        self.quality = int(np.clip(config.quality, 1, 100))
        self.padding = config.crop_padding
        self.want_full = config.mode in ("full", "both")
        self.want_crop = config.mode in ("crop", "both")
        self.queue: Queue = Queue(maxsize=config.queue_size)
        self.dropped = 0
        self._thread = Thread(target=self._run, name="snapshots", daemon=True)
        self._thread.start()

    def submit(self, annotated: np.ndarray, raw: np.ndarray,
               event: CrossingEvent) -> tuple[str, str]:
        if not (self.want_full or self.want_crop):
            return "", ""
        moment = event.moment
        day = self.root / f"{moment:%Y%m%d}"
        base = (f"{moment:%H%M%S}_{moment.microsecond // 1000:03d}"
                f"_{event.event}_id{event.global_id or event.track_id}_{event.role}")
        full = day / f"{base}_full.jpg" if self.want_full else None
        crop = day / f"{base}_crop.jpg" if self.want_crop else None
        try:
            self.queue.put((annotated.copy() if full else None,
                            raw.copy() if crop else None, event, full, crop), block=False)
        except Full:
            # A snapshot is evidence, not control flow: log the loss and let the
            # analytics keep its frame budget.
            self.dropped += 1
            LOGGER.warning("snapshot queue full, dropped event %s", event.event_id)
            return "", ""
        return (str(full) if full else ""), (str(crop) if crop else "")

    def _write_full(self, frame: np.ndarray, event: CrossingEvent, path: Path) -> None:
        x1, y1, x2, y2 = event.box
        cv2.rectangle(frame, (x1, y1), (x2, y2), HIGHLIGHT, 4)
        cv2.circle(frame, event.foot, 9, HIGHLIGHT, -1)
        banner = (f"{event.event.upper()}  ID:{event.global_id or event.track_id}"
                  f"  {event.role.upper()}  S:{event.staff_probability:.2f}"
                  f"  {event.moment:%Y-%m-%d %H:%M:%S}")
        draw_label(frame, banner, 18, 72, (0, 120, 220), scale=0.7)
        cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])

    def _write_crop(self, frame: np.ndarray, event: CrossingEvent, path: Path) -> None:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = event.box
        crop = frame[max(0, y1 - self.padding):min(height, y2 + self.padding),
                     max(0, x1 - self.padding):min(width, x2 + self.padding)]
        if crop.size:
            cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, self.quality])

    def _run(self) -> None:
        while True:
            job = self.queue.get()
            if job is None:
                break
            annotated, raw, event, full, crop = job
            try:
                (full or crop).parent.mkdir(parents=True, exist_ok=True)
                if full is not None and annotated is not None:
                    self._write_full(annotated, event, full)
                if crop is not None and raw is not None:
                    self._write_crop(raw, event, crop)
            except Exception as error:
                LOGGER.error("snapshot failed: %s", error)

    def close(self) -> None:
        self.queue.put(None)
        self._thread.join(timeout=30)
