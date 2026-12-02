"""Pre-roll buffer.

A visit recording that starts the instant the entry event fires is already too
late: the interesting part is the person walking up to the door.  The runner
pushes every frame into this ring, and the recorder flushes it into the file it
just opened.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np


class FrameRing:
    def __init__(self, seconds: float, fps: float, width: int | None = None):
        self.capacity = max(1, int(round(max(0.0, seconds) * max(1.0, fps))))
        self.width = width
        self._frames: deque[np.ndarray] = deque(maxlen=self.capacity)

    def _shrink(self, frame: np.ndarray) -> np.ndarray:
        # Storing full 2560x1440 frames for a 6 s pre-roll costs ~1.5 GB; the
        # ring holds them already scaled to the recording size instead.
        if not self.width or frame.shape[1] == self.width:
            return frame
        height = int(round(frame.shape[0] * self.width / frame.shape[1])) // 2 * 2
        return cv2.resize(frame, (self.width, height), interpolation=cv2.INTER_AREA)

    def push(self, frame: np.ndarray) -> None:
        if self.capacity <= 0:
            return
        self._frames.append(self._shrink(frame).copy())

    def drain(self) -> list[np.ndarray]:
        frames = list(self._frames)
        self._frames.clear()
        return frames

    def clear(self) -> None:
        self._frames.clear()

    def __len__(self) -> int:
        return len(self._frames)
