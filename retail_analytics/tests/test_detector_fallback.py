"""The detector's own pure logic: no torch, no weights, no GPU needed.

Covers the two changes made to support swapping in a small fine-tuned model:
a box-shaped mask fallback when a checkpoint has no segmentation head, and the
full-frame ROI override.
"""

from __future__ import annotations

import numpy as np

from retail_analytics.config import DoorConfig
from retail_analytics.geometry import build_geometry, with_full_frame_roi
from retail_analytics.models.detector import box_mask


def test_box_mask_fills_only_the_box():
    mask = box_mask((100, 100), (20, 30, 60, 80))
    assert mask[50, 40] == 1        # inside the box
    assert mask[10, 10] == 0        # outside it
    assert mask.sum() == (60 - 20) * (80 - 30)


def test_box_mask_clamps_to_the_frame():
    mask = box_mask((50, 50), (-20, -20, 200, 200))
    assert mask.shape == (50, 50)
    assert mask.sum() == 50 * 50    # the whole frame, not an out-of-bounds crash


def test_box_mask_never_produces_a_zero_area_mask():
    """A degenerate box must still leave at least one pixel true, or the
    classifier's mask-fill gate would reject it outright."""
    mask = box_mask((100, 100), (50, 50, 50, 50))
    assert mask.sum() >= 1


def test_full_frame_roi_replaces_the_door_crop_only():
    door = DoorConfig(point_a=(0, 500), point_b=(1920, 500), inside_point=(960, 200))
    geometry = build_geometry(door, 1920, 1080)
    assert geometry.roi != (0, 0, 1920, 1080)     # the normal door crop

    widened = with_full_frame_roi(geometry, 1920, 1080)
    assert widened.roi == (0, 0, 1920, 1080)
    # The line itself is untouched -- only where the detector looks changed.
    assert np.array_equal(widened.a, geometry.a)
    assert np.array_equal(widened.b, geometry.b)
    assert widened.side_threshold == geometry.side_threshold
