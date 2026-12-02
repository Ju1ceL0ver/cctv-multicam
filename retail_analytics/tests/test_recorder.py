"""Occupancy-gated recording: the state machine and the session bookkeeping."""

from __future__ import annotations

import numpy as np

from retail_analytics.config import RecordingConfig
from retail_analytics.recording.occupancy_recorder import (DRAINING, IDLE, RECORDING,
                                                           OccupancyRecorder)


def frame(value=90):
    return np.full((180, 320, 3), value, np.uint8)


def make_recorder(tmp_path, **overrides):
    defaults = dict(width=320, fps=25.0, codec="MJPG", quality=60,
                    pre_roll_seconds=1.0, post_roll_seconds=2.0,
                    max_session_minutes=60, queue_frames=200)
    defaults.update(overrides)
    closed: list = []
    recorder = OccupancyRecorder(RecordingConfig(**defaults), tmp_path, fps=25.0,
                                 site_id="test", camera="cam1",
                                 on_session_closed=closed.append)
    return recorder, closed


def test_nothing_is_recorded_while_the_shop_is_empty(tmp_path):
    recorder, closed = make_recorder(tmp_path)
    for step in range(50):
        recorder.update(frame(), customers_inside=0, staff_inside=0, now=float(step))
    assert recorder.state == IDLE
    assert not closed
    assert not list(tmp_path.rglob("*.avi"))


def test_a_customer_entering_opens_a_session_with_pre_roll(tmp_path):
    recorder, _ = make_recorder(tmp_path, pre_roll_seconds=1.0)
    for step in range(40):
        recorder.update(frame(), 0, 0, now=step * 0.04)      # fills the ring
    assert len(recorder.ring) == 25                          # 1 s at 25 fps
    recorder.update(frame(), 1, 0, now=2.0)
    assert recorder.state == RECORDING
    session = recorder.close()
    # 25 buffered frames plus the current one, each written exactly once.
    assert session.frames_written == 26


def test_the_session_closes_only_after_the_post_roll(tmp_path):
    recorder, closed = make_recorder(tmp_path, post_roll_seconds=2.0)
    recorder.update(frame(), 1, 0, now=0.0)
    recorder.update(frame(), 0, 0, now=1.0)
    assert recorder.state == DRAINING
    recorder.update(frame(), 0, 0, now=2.0)
    assert recorder.state == DRAINING, "still inside the post-roll"
    recorder.update(frame(), 0, 0, now=3.5)
    assert recorder.state == IDLE
    assert len(closed) == 1
    assert closed[0].closed_reason == "empty"


def test_a_customer_returning_during_the_post_roll_keeps_one_session(tmp_path):
    recorder, closed = make_recorder(tmp_path, post_roll_seconds=5.0)
    recorder.update(frame(), 1, 0, now=0.0)
    session_id = recorder.session_id
    recorder.update(frame(), 0, 0, now=1.0)
    assert recorder.state == DRAINING
    recorder.update(frame(), 1, 0, now=2.0)
    assert recorder.state == RECORDING
    assert recorder.session_id == session_id
    assert not closed


def test_staff_alone_do_not_start_a_recording(tmp_path):
    recorder, _ = make_recorder(tmp_path, staff_keeps_recording=False)
    recorder.update(frame(), customers_inside=0, staff_inside=3, now=0.0)
    assert recorder.state == IDLE


def test_staff_can_hold_a_recording_open_when_configured(tmp_path):
    recorder, _ = make_recorder(tmp_path, staff_keeps_recording=True)
    recorder.update(frame(), 0, 1, now=0.0)
    assert recorder.state == RECORDING


def test_the_entry_that_opens_a_session_is_counted_in_it(tmp_path):
    """The runner must call note_event AFTER update(); this pins the contract."""
    recorder, closed = make_recorder(tmp_path)
    recorder.update(frame(), customers_inside=1, staff_inside=0, now=0.0)
    recorder.note_event("entry", track_id=7, role="customer")
    recorder.update(frame(), 0, 0, now=1.0)
    recorder.update(frame(), 0, 0, now=10.0)
    assert len(closed) == 1
    assert closed[0].entry_events == 1
    assert closed[0].customers == {7}
    assert closed[0].peak_occupancy == 1


def test_staff_crossings_do_not_count_as_customers(tmp_path):
    recorder, _ = make_recorder(tmp_path)
    recorder.update(frame(), 1, 0, now=0.0)
    recorder.note_event("entry", track_id=7, role="staff")
    recorder.note_event("entry", track_id=8, role="customer")
    assert recorder.session.entry_events == 2
    assert recorder.session.customers == {8}


def test_a_stuck_occupancy_count_cannot_produce_an_endless_file(tmp_path):
    from datetime import timedelta
    recorder, closed = make_recorder(tmp_path, max_session_minutes=30)
    recorder.update(frame(), 1, 0, now=0.0)
    recorder.session.started_at -= timedelta(hours=1)     # pretend it ran too long
    recorder.update(frame(), 1, 0, now=1.0)
    assert len(closed) == 1
    assert closed[0].closed_reason == "max_duration"


def test_max_session_minutes_zero_means_no_limit(tmp_path):
    from datetime import timedelta
    recorder, closed = make_recorder(tmp_path, max_session_minutes=0)
    recorder.update(frame(), 1, 0, now=0.0)
    recorder.session.started_at -= timedelta(hours=12)
    recorder.update(frame(), 1, 0, now=1.0)
    assert closed == []
    assert recorder.state == RECORDING


def test_close_finishes_an_open_session(tmp_path):
    recorder, closed = make_recorder(tmp_path)
    recorder.update(frame(), 1, 0, now=0.0)
    session = recorder.close()
    assert session is not None and session.closed_reason == "shutdown"
    assert session.frames_written >= 1
    assert list(tmp_path.rglob("*.avi"))


def test_close_on_an_idle_recorder_is_harmless(tmp_path):
    recorder, _ = make_recorder(tmp_path)
    assert recorder.close() is None
