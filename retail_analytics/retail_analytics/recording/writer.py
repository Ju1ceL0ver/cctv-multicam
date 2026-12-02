"""Video encoders that never run on the capture/inference thread."""

from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path
from queue import Full, Queue
from threading import Thread

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)


def open_writer(path: Path, width: int, height: int, fps: float,
                codec: str, quality: int) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec),
                             max(1.0, float(fps)), (int(width), int(height)))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create video file: {path}")
    writer.set(cv2.VIDEOWRITER_PROP_QUALITY, int(np.clip(quality, 1, 100)))
    return writer


def extension_for(codec: str) -> str:
    return "avi" if codec.upper() == "MJPG" else "mp4"


class _WriterThread:
    """Shared plumbing: a queue, a thread, and a resize-to-target on write."""

    def __init__(self, width: int, height: int, fps: float, codec: str,
                 quality: int, queue_size: int, name: str):
        self.width, self.height = int(width), int(height)
        self.fps, self.codec, self.quality = float(fps), codec, int(quality)
        self.queue: Queue = Queue(maxsize=queue_size)
        self.frames_written = 0
        self.frames_dropped = 0
        self._thread = Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def _fit(self, frame: np.ndarray) -> np.ndarray:
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            return cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return frame

    def _run(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def close(self) -> None:
        self.queue.put(None)
        self._thread.join(timeout=30)


class SegmentedWriter(_WriterThread):
    """Always-on recorder that rolls over to a new file every N minutes."""

    def __init__(self, output_dir: Path, mode: str, width: int, height: int, fps: float,
                 codec: str, quality: int, segment_minutes: int, queue_size: int):
        self.output_dir = output_dir / "recordings"
        self.mode = mode
        self.segment_seconds = max(1, segment_minutes) * 60
        self.writer: cv2.VideoWriter | None = None
        self.started_at = 0.0
        super().__init__(width, height, fps, codec, quality, queue_size, f"video-{mode}")

    def submit(self, frame: np.ndarray) -> None:
        # Deliberately blocking: silently dropping frames would make the
        # recording lie about how long a visit lasted.
        self.queue.put(frame.copy())

    def _open_next(self) -> None:
        if self.writer is not None:
            self.writer.release()
        name = f"{datetime.now():%Y%m%d_%H%M%S}_{self.mode}.{extension_for(self.codec)}"
        self.writer = open_writer(self.output_dir / name, self.width, self.height,
                                  self.fps, self.codec, self.quality)
        self.started_at = time.monotonic()
        LOGGER.info("recording -> %s", name)

    def _run(self) -> None:
        while True:
            frame = self.queue.get()
            if frame is None:
                break
            try:
                if self.writer is None or time.monotonic() - self.started_at >= self.segment_seconds:
                    self._open_next()
                self.writer.write(self._fit(frame))
                self.frames_written += 1
            except Exception as error:
                LOGGER.error("segmented writer failed: %s", error)
        if self.writer is not None:
            self.writer.release()


class SessionWriter(_WriterThread):
    """One file for one visit session, opened and closed on demand."""

    def __init__(self, path: Path, width: int, height: int, fps: float,
                 codec: str, quality: int, queue_size: int):
        self.path = path
        self.writer: cv2.VideoWriter | None = None
        super().__init__(width, height, fps, codec, quality, queue_size,
                         f"session-{path.stem}")

    def submit(self, frame: np.ndarray, block: bool = True) -> bool:
        try:
            self.queue.put(frame.copy(), block=block, timeout=None if block else 0)
            return True
        except Full:
            self.frames_dropped += 1
            return False

    def _run(self) -> None:
        while True:
            frame = self.queue.get()
            if frame is None:
                break
            try:
                if self.writer is None:
                    self.writer = open_writer(self.path, self.width, self.height,
                                              self.fps, self.codec, self.quality)
                self.writer.write(self._fit(frame))
                self.frames_written += 1
            except Exception as error:
                LOGGER.error("session writer failed (%s): %s", self.path.name, error)
        if self.writer is not None:
            self.writer.release()
