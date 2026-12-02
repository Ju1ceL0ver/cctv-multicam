"""Door-line geometry in three coordinate systems.

* reference  -- the 1920x1080 frame the line was authored against
* frame      -- the resolution the camera actually delivers
* roi        -- the door crop the detector runs on

Everything downstream works in FRAME coordinates.  Detections produced on the
ROI are translated once, right after the detector, so tracker state, geometry
and drawing never disagree about where a person is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DoorGeometry:
    a: np.ndarray            # line start, frame coordinates
    b: np.ndarray            # line end, frame coordinates
    inside: np.ndarray       # a point on the shop side, frame coordinates
    roi: tuple[int, int, int, int]
    scale: tuple[float, float]
    side_threshold: float    # in frame pixels
    min_travel: float        # in frame pixels

    @property
    def roi_size(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.roi
        return x2 - x1, y2 - y1

    def signed_distance(self, point: np.ndarray) -> float:
        """Perpendicular distance to the line; positive on the shop side."""
        vector = self.b - self.a
        length = float(np.linalg.norm(vector)) or 1.0
        def cross(offset: np.ndarray) -> float:
            return float(vector[0] * offset[1] - vector[1] * offset[0])
        distance = cross(np.asarray(point, dtype=np.float32) - self.a) / length
        reference = cross(self.inside - self.a) / length
        return distance if reference >= 0 else -distance

    def side(self, point: np.ndarray) -> int:
        """+1 inside, -1 outside, 0 undecided (inside the hysteresis band)."""
        distance = self.signed_distance(point)
        if abs(distance) < self.side_threshold:
            return 0
        return 1 if distance > 0 else -1


def build_geometry(door, frame_width: int, frame_height: int) -> DoorGeometry:
    reference_width, reference_height = door.reference_size
    sx = frame_width / reference_width
    sy = frame_height / reference_height
    scale = np.array([sx, sy], dtype=np.float32)

    a = np.asarray(door.point_a, dtype=np.float32) * scale
    b = np.asarray(door.point_b, dtype=np.float32) * scale
    inside = np.asarray(door.inside_point, dtype=np.float32) * scale

    pad_x, pad_y = door.roi_padding * sx, door.roi_padding * sy
    xs = (a[0], b[0], inside[0])
    ys = (a[1], b[1], inside[1])
    x1 = int(max(0, min(xs) - pad_x))
    y1 = int(max(0, min(ys) - pad_y))
    x2 = int(min(frame_width, max(xs) + pad_x))
    y2 = int(min(frame_height, max(ys) + pad_y))
    if x2 - x1 < 32 or y2 - y1 < 32:      # a degenerate ROI would silently break everything
        x1, y1, x2, y2 = 0, 0, frame_width, frame_height

    # Thresholds are authored in reference pixels; convert with the mean scale
    # so a 4:3 vs 16:9 sensor does not change the effective band width.
    mean_scale = float((sx + sy) / 2)
    return DoorGeometry(
        a=a, b=b, inside=inside, roi=(x1, y1, x2, y2), scale=(sx, sy),
        side_threshold=float(door.side_threshold) * mean_scale,
        min_travel=0.0,
    )


def with_travel(geometry: DoorGeometry, min_travel_reference: float) -> DoorGeometry:
    mean_scale = float(sum(geometry.scale) / 2)
    return DoorGeometry(
        a=geometry.a, b=geometry.b, inside=geometry.inside, roi=geometry.roi,
        scale=geometry.scale, side_threshold=geometry.side_threshold,
        min_travel=min_travel_reference * mean_scale,
    )


def with_full_frame_roi(geometry: DoorGeometry, width: int, height: int) -> DoorGeometry:
    """Widen the detection ROI to the whole frame.

    For use once a detector is fast enough (typically a small fine-tuned model,
    see ``retail_analytics/annotate``) that the door-crop optimisation is no
    longer needed. The line, inside point and thresholds are untouched -- only
    where the detector looks changes, not where a crossing is judged.
    """
    return DoorGeometry(a=geometry.a, b=geometry.b, inside=geometry.inside,
                        roi=(0, 0, width, height), scale=geometry.scale,
                        side_threshold=geometry.side_threshold, min_travel=geometry.min_travel)


def clip_box(box, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (float(value) for value in box)
    x1 = int(np.clip(round(x1), 0, max(width - 1, 0)))
    y1 = int(np.clip(round(y1), 0, max(height - 1, 0)))
    x2 = int(np.clip(round(x2), x1 + 1, width))
    y2 = int(np.clip(round(y2), y1 + 1, height))
    return x1, y1, x2, y2


def foot_point(box) -> np.ndarray:
    """Ground contact point: bottom-centre of the box."""
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2.0, y2], dtype=np.float32)
