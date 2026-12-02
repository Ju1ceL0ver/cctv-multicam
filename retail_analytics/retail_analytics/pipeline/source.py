"""Frame sources.

RTSP is read on its own thread that always keeps only the newest frame.  The old
code called ``cap.read()`` inline, so whenever inference fell behind the camera
the decoder queue filled up and every subsequent frame was minutes stale -- which
looks exactly like broken tracking.  Dropping stale frames is the correct
trade-off for live analytics; the raw recorder still receives every frame it is
given, it is only the *analytics* that skips.

File sources deliberately do NOT drop: an offline re-run must see every frame.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from threading import Event, Lock, Thread

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)


class FrameSource:
    fps: float = 25.0
    width: int = 0
    height: int = 0

    def read(self) -> tuple[bool, np.ndarray | None]:
        raise NotImplementedError

    def release(self) -> None:
        raise NotImplementedError

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.release()


class RtspSource(FrameSource):
    def __init__(self, url: str, transport: str = "tcp", reconnect_delay: float = 2.0,
                 redacted: str = ""):
        # UDP packet loss shreds tracks far more effectively than any tracker
        # parameter, so TCP is the default.
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", f"rtsp_transport;{transport}")
        self.url, self.redacted = url, redacted or "rtsp://***"
        self.reconnect_delay = reconnect_delay
        self._lock = Lock()
        self._stop = Event()
        self._frame: np.ndarray | None = None
        self._stamp = 0.0
        self._generation = 0
        self._last_taken = -1
        self.reconnects = 0
        self.dropped = 0

        capture = self._open()
        ok, frame = capture.read()
        if not ok or frame is None:
            capture.release()
            raise RuntimeError(f"Cannot read from {self.redacted}")
        self.height, self.width = frame.shape[:2]
        self.fps = float(capture.get(cv2.CAP_PROP_FPS) or 0) or 20.0
        self._capture = capture
        self._frame, self._stamp, self._generation = frame, time.monotonic(), 1
        self._dead = False
        self._thread = Thread(target=self._guarded_run, name="rtsp-reader", daemon=True)
        self._thread.start()
        LOGGER.info("camera %s %dx%d @ %.1f fps", self.redacted, self.width, self.height, self.fps)

    def _open(self) -> cv2.VideoCapture:
        capture = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return capture

    def _guarded_run(self) -> None:
        """Belt and suspenders: `_run` already catches what is known to throw
        (read() raising cv2.error). If something unanticipated still escapes
        it, this is the last line of defence -- the thread is marked dead
        instead of vanishing silently, so `read()` can say why it stopped
        rather than have the caller mistake it for a normal end of stream."""
        try:
            self._run()
        except Exception as error:
            LOGGER.critical("camera %s: reader thread crashed: %s: %s -- "
                            "no more frames will arrive from this source",
                            self.redacted, type(error).__name__, error, exc_info=True)
        finally:
            self._dead = True

    def _run(self) -> None:
        # This thread must never die quietly: it is the only thing feeding the
        # analytics loop, and a dead reader thread looks from the outside like
        # a normal end of stream -- the main loop times out waiting for a new
        # frame and shuts down "cleanly" after hours of otherwise-healthy
        # operation, exactly as if the video had simply ended.
        #
        # `ok, frame = capture.read()` returning False is the documented way a
        # lost connection is reported, and that path already reconnects. What
        # is NOT documented, and did happen in practice after ~2h41m of a real
        # RTSP feed, is `read()` raising `cv2.error` -- a C++ exception surfaced
        # into Python -- instead of returning False. An uncaught exception here
        # is silently swallowed by the thread (Python prints a traceback to
        # stderr and the thread simply ends), so it must be caught explicitly
        # and treated exactly like a lost connection: reconnect and carry on.
        while not self._stop.is_set():
            try:
                ok, frame = self._capture.read()
            except Exception as error:
                LOGGER.error("camera %s: read() raised %s: %s, reconnecting",
                             self.redacted, type(error).__name__, error)
                ok, frame = False, None
            if not ok or frame is None:
                LOGGER.warning("camera %s: stream lost, reconnecting", self.redacted)
                try:
                    self._capture.release()
                except Exception as error:
                    LOGGER.debug("camera %s: release() failed: %s", self.redacted, error)
                self.reconnects += 1
                if self._stop.wait(self.reconnect_delay):
                    break
                try:
                    self._capture = self._open()
                except Exception as error:
                    LOGGER.error("camera %s: reopen failed: %s", self.redacted, error)
                continue
            with self._lock:
                if self._frame is not None and self._generation != self._last_taken:
                    self.dropped += 1
                self._frame, self._stamp = frame, time.monotonic()
                self._generation += 1

    def read(self, timeout: float = 10.0) -> tuple[bool, np.ndarray | None]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if self._frame is not None and self._generation != self._last_taken:
                    self._last_taken = self._generation
                    return True, self._frame
            if self._dead:
                # Distinct from an ordinary stall: the reader will never
                # produce another frame, so waiting out the rest of the
                # timeout would only delay the runner noticing.
                LOGGER.critical("camera %s: reader thread is dead, no frames possible",
                                self.redacted)
                break
            time.sleep(0.002)
        return False, None

    def release(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self._capture.release()


class VideoFileSource(FrameSource):
    def __init__(self, path: str | Path, start_frame: int = 0, skip_frames: int = 0,
                 max_frames: int | None = None):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self._capture = cv2.VideoCapture(str(self.path))
        if not self._capture.isOpened():
            raise RuntimeError(f"Cannot open video: {self.path}")
        self.fps = float(self._capture.get(cv2.CAP_PROP_FPS) or 0) or 25.0
        self.width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total = int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.max_frames = max_frames
        self._read = 0
        if start_frame > 0:
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        for _ in range(max(0, skip_frames)):
            # Damaged AVIs seek incorrectly; decoding forward always works.
            if not self._capture.read()[0]:
                raise RuntimeError("Video ended while seeking")
        LOGGER.info("video %s %dx%d @ %.1f fps (%d frames)",
                    self.path.name, self.width, self.height, self.fps, self.total)

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.max_frames is not None and self._read >= self.max_frames:
            return False, None
        ok, frame = self._capture.read()
        self._read += ok
        return ok, frame if ok else None

    def release(self) -> None:
        self._capture.release()


def open_source(config, source: str | None = None, **kwargs) -> FrameSource:
    """RTSP when no explicit source is given, otherwise a file."""
    if source:
        return VideoFileSource(source, **kwargs)
    return RtspSource(config.camera.rtsp_url(), config.camera.rtsp_transport,
                      config.runtime.reconnect_delay_seconds,
                      config.camera.redacted_url())
