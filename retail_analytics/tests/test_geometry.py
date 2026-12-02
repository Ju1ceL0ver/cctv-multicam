from __future__ import annotations

import numpy as np

from retail_analytics.config import DoorConfig
from retail_analytics.geometry import build_geometry, clip_box, foot_point


def test_inside_point_is_positive():
    door = DoorConfig(point_a=(0, 500), point_b=(1920, 500), inside_point=(960, 200))
    geometry = build_geometry(door, 1920, 1080)
    assert geometry.signed_distance(np.array([960, 200], np.float32)) > 0
    assert geometry.signed_distance(np.array([960, 900], np.float32)) < 0
    assert geometry.side(np.array([960, 200], np.float32)) == 1
    assert geometry.side(np.array([960, 900], np.float32)) == -1


def test_hysteresis_band_returns_zero():
    door = DoorConfig(point_a=(0, 500), point_b=(1920, 500), inside_point=(960, 200),
                      side_threshold=20.0)
    geometry = build_geometry(door, 1920, 1080)
    assert geometry.side(np.array([960, 495], np.float32)) == 0


def test_geometry_scales_to_the_real_resolution():
    """The line is authored at 1920x1080 but the camera sends 2560x1440."""
    door = DoorConfig(point_a=(435, 569), point_b=(735, 424), inside_point=(764, 599))
    geometry = build_geometry(door, 2560, 1440)
    assert np.allclose(geometry.a, [435 * 4 / 3, 569 * 4 / 3])
    x1, y1, x2, y2 = geometry.roi
    assert 0 <= x1 < x2 <= 2560 and 0 <= y1 < y2 <= 1440


def test_degenerate_roi_falls_back_to_the_full_frame():
    door = DoorConfig(point_a=(10, 10), point_b=(11, 11), inside_point=(12, 12),
                      roi_padding=0)
    assert build_geometry(door, 1920, 1080).roi == (0, 0, 1920, 1080)


def test_clip_box_stays_in_bounds_and_stays_non_empty():
    assert clip_box((-50, -50, 5000, 5000), 1920, 1080) == (0, 0, 1920, 1080)
    x1, y1, x2, y2 = clip_box((100, 100, 100, 100), 1920, 1080)
    assert x2 > x1 and y2 > y1


def test_foot_point_is_bottom_centre():
    assert np.allclose(foot_point((100, 200, 300, 600)), [200, 600])
