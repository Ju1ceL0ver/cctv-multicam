"""Ring buffer, stitcher and CSV header handling."""

from __future__ import annotations

import csv

import numpy as np

from retail_analytics.config import TrackerConfig
from retail_analytics.models.stitcher import TrackStitcher
from retail_analytics.models.tracker import Track, parse_tracks
from retail_analytics.recording.ring import FrameRing
from retail_analytics.sinks.csv_sink import append_row, ensure_header


def frame(width=640, height=360, value=7):
    return np.full((height, width, 3), value, np.uint8)


def test_ring_keeps_only_the_last_n_seconds():
    ring = FrameRing(seconds=2.0, fps=10.0)
    for _ in range(100):
        ring.push(frame())
    assert len(ring) == 20
    assert len(ring.drain()) == 20
    assert len(ring) == 0


def test_ring_downscales_to_the_recording_width():
    ring = FrameRing(seconds=1.0, fps=5.0, width=320)
    ring.push(frame(1920, 1080))
    assert ring.drain()[0].shape[1] == 320


def test_ring_with_zero_seconds_is_inert():
    ring = FrameRing(seconds=0.0, fps=25.0)
    ring.push(frame())
    assert len(ring.drain()) <= 1


def test_parse_tracks_ignores_malformed_rows():
    raw = np.array([
        [10, 20, 60, 200, 5, 0.9, 0, 0],
        [10, 20, 60, 200, 6, 0.9, 0, 99],    # detection index out of range
        [10, 20, 60, 200, -1, 0.9, 0, 1],    # negative id
    ], dtype=np.float32)
    tracks = parse_tracks(raw, detection_count=2)
    assert [t.track_id for t in tracks] == [5]


def test_stitcher_reattaches_a_track_that_reappears_nearby():
    config = TrackerConfig(stitch_max_gap_seconds=4.0, stitch_max_distance_px=260.0)
    stitcher = TrackStitcher(config)
    original = [Track(1, (100, 100, 180, 300), 0.9, 0)]
    for step in range(5):
        stitcher.update(original, {}, now=float(step))
    first_global = stitcher.global_id(1)

    stitcher.update([], {}, now=6.0)                      # track 1 is lost
    merges = stitcher.update([Track(2, (120, 100, 200, 300), 0.9, 0)], {}, now=7.0)
    assert merges == [(1, 2)]
    assert stitcher.global_id(2) == first_global


def test_stitcher_does_not_reattach_across_the_room():
    config = TrackerConfig(stitch_max_gap_seconds=4.0, stitch_max_distance_px=100.0)
    stitcher = TrackStitcher(config)
    stitcher.update([Track(1, (100, 100, 180, 300), 0.9, 0)], {}, now=0.0)
    stitcher.update([], {}, now=1.0)
    merges = stitcher.update([Track(2, (1500, 900, 1580, 1100), 0.9, 0)], {}, now=2.0)
    assert merges == []
    assert stitcher.global_id(2) != stitcher.global_of.get(1)


def test_stitcher_rejects_a_mismatched_appearance():
    config = TrackerConfig(stitch_max_appearance_distance=0.2, stitch_max_distance_px=400.0)
    stitcher = TrackStitcher(config)
    left = np.array([1.0, 0.0], np.float32)
    right = np.array([0.0, 1.0], np.float32)
    stitcher.update([Track(1, (100, 100, 180, 300), 0.9, 0)], {1: left}, now=0.0)
    stitcher.update([], {}, now=1.0)
    assert stitcher.update([Track(2, (120, 100, 200, 300), 0.9, 0)], {2: right}, now=2.0) == []


def test_stitching_can_be_disabled():
    config = TrackerConfig(stitch_enabled=False)
    stitcher = TrackStitcher(config)
    stitcher.update([Track(1, (100, 100, 180, 300), 0.9, 0)], {}, now=0.0)
    stitcher.update([], {}, now=1.0)
    assert stitcher.update([Track(2, (110, 100, 190, 300), 0.9, 0)], {}, now=2.0) == []


def test_a_changed_header_rotates_the_old_file(tmp_path):
    """The old code appended new-order rows under an old header, shifting columns."""
    path = tmp_path / "events.csv"
    ensure_header(path, ["a", "b"])
    append_row(path, ["a", "b"], {"a": 1, "b": 2})
    ensure_header(path, ["a", "b", "c"])
    append_row(path, ["a", "b", "c"], {"a": 3, "b": 4, "c": 5})

    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert rows == [{"a": "3", "b": "4", "c": "5"}]
    assert len(list(tmp_path.glob("events.*.old.csv"))) == 1


def test_an_unchanged_header_is_left_alone(tmp_path):
    path = tmp_path / "events.csv"
    ensure_header(path, ["a", "b"])
    append_row(path, ["a", "b"], {"a": 1, "b": 2})
    ensure_header(path, ["a", "b"])
    append_row(path, ["a", "b"], {"a": 3, "b": 4})
    assert len(list(csv.DictReader(path.open(encoding="utf-8")))) == 2
