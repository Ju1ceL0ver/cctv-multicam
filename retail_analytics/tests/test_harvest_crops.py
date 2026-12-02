"""Crop harvesting for the classifier's browser labeller.

The filename it writes must be understood by training/data.py's own group
parser (sample_group), or the leak-free split silently treats every crop from
a session as its own group of one -- defeating the whole point.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from retail_analytics.dataset.harvest_crops import _video_hash
from retail_analytics.training.data import sample_group


def synthetic_name(camera: str, session_start: datetime, frame_index: int, fps: float,
                   box=(100, 200, 300, 500), track_id: int = 3, vhash: str = "deadbeef") -> str:
    session_tag = f"{session_start:%Y-%m-%d_%H-%M-%S}"
    moment = session_start + timedelta(seconds=frame_index / fps)
    x1, y1, x2, y2 = box
    return (f"{camera}_{session_tag}__vhash_{vhash}"
           f"__t_{moment:%H-%M-%S}-{moment.microsecond // 1000:03d}"
           f"__f_{frame_index:09d}__bbox_{x1:04d}-{y1:04d}-{x2:04d}-{y2:04d}"
           f"__det_{track_id:03d}.jpg")


def test_the_harvested_filename_is_understood_by_sample_group():
    start = datetime(2026, 8, 29, 14, 5, 30)
    name = synthetic_name("cam1", start, frame_index=250, fps=25.0)
    assert sample_group(name) == "cam1/2026-08-29_14-05-30"


def test_two_frames_from_the_same_video_share_one_group():
    start = datetime(2026, 8, 29, 14, 5, 30)
    first = synthetic_name("cam1", start, frame_index=0, fps=25.0)
    later = synthetic_name("cam1", start, frame_index=5000, fps=25.0)
    assert sample_group(first) == sample_group(later)


def test_two_different_recordings_are_different_groups():
    a = synthetic_name("cam1", datetime(2026, 8, 29, 14, 5, 30), frame_index=0, fps=25.0)
    b = synthetic_name("cam1", datetime(2026, 8, 29, 18, 0, 0), frame_index=0, fps=25.0)
    assert sample_group(a) != sample_group(b)


def test_video_hash_is_deterministic_and_short():
    from pathlib import Path
    path = Path("/some/recording.mp4")
    assert _video_hash(path) == _video_hash(path)
    assert len(_video_hash(path)) == 8


def test_video_hash_differs_for_different_videos():
    from pathlib import Path
    assert _video_hash(Path("/a.mp4")) != _video_hash(Path("/b.mp4"))
