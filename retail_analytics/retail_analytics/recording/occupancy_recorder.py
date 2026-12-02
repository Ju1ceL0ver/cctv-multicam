"""Record video only while customers are inside the shop.

State machine::

    IDLE  --(first customer enters)-->  RECORDING
    RECORDING --(occupancy drops to 0)--> DRAINING
    DRAINING --(post-roll elapsed)--> IDLE
    DRAINING --(a customer enters again)--> RECORDING   (same file, same session)

The pre-roll ring is flushed into the file at the IDLE -> RECORDING edge, so a
session video starts a few seconds *before* the customer crossed the line.
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path

import numpy as np

from ..types import VisitSession, local_now
from .ring import FrameRing
from .writer import SessionWriter, extension_for

LOGGER = logging.getLogger(__name__)

IDLE, RECORDING, DRAINING = "idle", "recording", "draining"


class OccupancyRecorder:
    def __init__(self, config, output_dir: Path, fps: float,
                 site_id: str = "", camera: str = "", on_session_closed=None):
        self.config = config
        self.output_dir = output_dir / "sessions"
        self.fps = max(1.0, float(config.fps or fps))
        self.site_id, self.camera = site_id, camera
        self.on_session_closed = on_session_closed

        self.state = IDLE
        self.session: VisitSession | None = None
        self.writer: SessionWriter | None = None
        self.ring = FrameRing(config.pre_roll_seconds, self.fps, config.width or None)
        self._drain_started_at = 0.0
        self._target_size: tuple[int, int] | None = None
        self.sessions_closed: list[VisitSession] = []

    # ---- helpers --------------------------------------------------------
    @property
    def recording(self) -> bool:
        return self.state in (RECORDING, DRAINING)

    @property
    def session_id(self) -> str:
        return self.session.session_id if self.session else ""

    def _target(self, frame: np.ndarray) -> tuple[int, int]:
        if self._target_size is None:
            width = self.config.width or frame.shape[1]
            height = int(round(frame.shape[0] * width / frame.shape[1])) // 2 * 2
            self._target_size = (int(width), int(height))
        return self._target_size

    def _open(self, frame: np.ndarray) -> None:
        moment = local_now()
        session_id = f"{moment:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
        width, height = self._target(frame)
        path = self.output_dir / f"{moment:%Y%m%d}" / f"{session_id}.{extension_for(self.config.codec)}"
        self.writer = SessionWriter(path, width, height, self.fps, self.config.codec,
                                    self.config.quality, self.config.queue_frames)
        self.session = VisitSession(session_id=session_id, started_at=moment,
                                    site_id=self.site_id, camera=self.camera,
                                    video_path=str(path))
        for buffered in self.ring.drain():
            self.writer.submit(buffered)
        LOGGER.info("visit session %s started -> %s (pre-roll %d frames)",
                    session_id, path.name, self.writer.queue.qsize())

    def _close(self, reason: str) -> VisitSession | None:
        if self.writer is None or self.session is None:
            self.state = IDLE
            return None
        self.writer.close()
        self.session.ended_at = local_now()
        self.session.frames_written = self.writer.frames_written
        self.session.closed_reason = reason
        closed = self.session
        LOGGER.info("visit session %s closed (%s): %.0fs, %d customers, %d frames",
                    closed.session_id, reason,
                    (closed.ended_at - closed.started_at).total_seconds(),
                    len(closed.customers), closed.frames_written)
        self.writer, self.session = None, None
        self.state = IDLE
        self.sessions_closed.append(closed)
        if self.on_session_closed is not None:
            try:
                self.on_session_closed(closed)
            except Exception as error:
                LOGGER.error("session callback failed: %s", error)
        return closed

    # ---- per-frame API --------------------------------------------------
    def update(self, frame: np.ndarray, customers_inside: int, staff_inside: int,
               now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        occupied = customers_inside > 0 or (
            self.config.staff_keeps_recording and staff_inside > 0)

        if self.state == IDLE:
            if not occupied:
                self.ring.push(frame)
                return
            # _open drains the ring (earlier frames only); the current frame is
            # submitted once, below, like every other recorded frame.
            self._open(frame)
            self.state = RECORDING

        if self.state == RECORDING and not occupied:
            self.state = DRAINING
            self._drain_started_at = now
        elif self.state == DRAINING and occupied:
            self.state = RECORDING

        if self.writer is not None and self.session is not None:
            self.writer.submit(frame)
            self.session.peak_occupancy = max(self.session.peak_occupancy, customers_inside)

            elapsed = (local_now() - self.session.started_at).total_seconds()
            if 0 < self.config.max_session_minutes * 60 <= elapsed:
                # A stuck occupancy count must not produce a 12-hour file.
                self._close("max_duration")
                self.ring.clear()
                return

        if self.state == DRAINING and now - self._drain_started_at >= self.config.post_roll_seconds:
            self._close("empty")
            self.ring.clear()

    # ---- event hooks ----------------------------------------------------
    def note_event(self, event: str, track_id: int, role: str) -> None:
        if self.session is None:
            return
        if event == "entry":
            self.session.entry_events += 1
            if role != "staff":
                self.session.customers.add(track_id)
        elif event == "exit":
            self.session.exit_events += 1

    def close(self) -> VisitSession | None:
        self.ring.clear()
        return self._close("shutdown")
