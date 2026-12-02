"""Staff / customer role fusion with crop-quality gating.

Two changes against the original ``retail_realtime.py``:

* The old code classified every track twice a second for its first five seconds
  and then froze the answer forever.  A person who happened to be occluded,
  tiny or motion-blurred in those first five seconds was mislabelled for their
  whole visit.  Here a role only locks once the evidence is strong AND there
  have been enough *usable* samples; otherwise the EMA keeps updating.

* A crop is only classified if it is worth classifying.  Tiny, blurred,
  mask-less or ROI-clipped crops produce arbitrary logits and, because the EMA
  has memory, one such sample poisons the track.  ``CropQuality`` rejects them
  before they ever reach the network.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from ..types import Role


def sigmoid(value: float) -> float:
    value = float(np.clip(value, -20.0, 20.0))
    return float(1.0 / (1.0 + np.exp(-value)))


@dataclass
class RoleState:
    log_odds: float = 0.0
    samples: int = 0
    rejected: int = 0
    locked: bool = False
    first_seen_at: float = 0.0
    last_classified_at: float = -1e9
    entered: bool = False

    @property
    def staff_probability(self) -> float:
        return sigmoid(self.log_odds)


@dataclass
class CropQuality:
    ok: bool
    reason: str = ""
    sharpness: float = 0.0
    fill: float = 0.0


class RoleTracker:
    def __init__(self, config, roi_size: tuple[int, int] | None = None):
        self.config = config
        self.roi_size = roi_size
        self.states: dict[int, RoleState] = {}

    def state(self, track_id: int) -> RoleState:
        state = self.states.get(track_id)
        if state is None:
            state = RoleState(first_seen_at=time.monotonic())
            self.states[track_id] = state
        return state

    # ---- quality gate ---------------------------------------------------
    def assess(self, crop: np.ndarray, mask_crop: np.ndarray,
               box: tuple[int, int, int, int], bounds: tuple[int, int]) -> CropQuality:
        config = self.config
        x1, y1, x2, y2 = box
        width, height = x2 - x1, y2 - y1
        if crop.size == 0:
            return CropQuality(False, "empty")
        if height < config.min_box_height or width < config.min_box_width:
            return CropQuality(False, "too_small")

        margin = config.border_margin
        frame_width, frame_height = bounds
        if x1 <= margin or y1 <= margin or x2 >= frame_width - margin or y2 >= frame_height - margin:
            # A person half outside the detection window is half a person: the
            # classifier was never trained on those.
            return CropQuality(False, "clipped")

        mask_area = float(np.count_nonzero(mask_crop))
        fill = mask_area / float(max(1, width * height))
        if fill < config.min_mask_fill:
            return CropQuality(False, "mask_too_thin", fill=fill)

        grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        sharpness = float(cv2.Laplacian(grey, cv2.CV_64F).var())
        if sharpness < config.min_sharpness:
            return CropQuality(False, "blurred", sharpness=sharpness, fill=fill)
        return CropQuality(True, sharpness=sharpness, fill=fill)

    def should_classify(self, track_id: int, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        state = self.state(track_id)
        if state.locked or state.samples >= self.config.max_samples_per_track:
            return False
        return now - state.last_classified_at >= 1.0 / max(0.1, self.config.max_hz)

    # ---- evidence -------------------------------------------------------
    def observe(self, track_id: int, logit: float, now: float | None = None) -> RoleState:
        now = time.monotonic() if now is None else now
        state = self.state(track_id)
        alpha = self.config.ema_alpha
        limit = self.config.log_odds_limit
        state.log_odds = float(logit) if state.samples == 0 else (
            (1.0 - alpha) * state.log_odds + alpha * float(logit))
        state.log_odds = float(np.clip(state.log_odds, -limit, limit))
        state.samples += 1
        state.last_classified_at = now

        if not state.locked and state.samples >= self.config.min_samples_to_lock:
            probability = state.staff_probability
            confidence = max(probability, 1.0 - probability)
            if confidence >= self.config.lock_confidence:
                state.locked = True
        return state

    def reject(self, track_id: int) -> None:
        self.state(track_id).rejected += 1

    def mark_entered(self, track_id: int) -> None:
        self.state(track_id).entered = True

    def role(self, track_id: int) -> Role:
        state = self.states.get(track_id)
        if state is None:
            return "unknown"
        if state.samples and state.staff_probability >= self.config.staff_threshold:
            return "staff"
        if state.entered:
            return "customer"
        if state.samples == 0:
            return "unknown"
        return "passerby"

    def is_staff(self, track_id: int) -> bool:
        return self.role(track_id) == "staff"

    def merge(self, source_id: int, target_id: int) -> None:
        """Fold a stitched-away track's evidence into its parent track."""
        source = self.states.pop(source_id, None)
        if source is None:
            return
        target = self.states.setdefault(target_id, RoleState(first_seen_at=source.first_seen_at))
        total = target.samples + source.samples
        if total:
            target.log_odds = (target.log_odds * target.samples
                               + source.log_odds * source.samples) / total
        target.samples = total
        target.entered = target.entered or source.entered
        target.locked = target.locked or source.locked
        target.first_seen_at = min(target.first_seen_at or source.first_seen_at,
                                   source.first_seen_at or target.first_seen_at)

    def forget(self, track_id: int) -> None:
        self.states.pop(track_id, None)


ROLE_COLORS: dict[str, tuple[int, int, int]] = {
    "staff": (255, 80, 0),
    "customer": (0, 210, 0),
    "passerby": (100, 100, 255),
    "unknown": (170, 170, 170),
}


def role_color(role: str) -> tuple[int, int, int]:
    return ROLE_COLORS.get(role, ROLE_COLORS["unknown"])
