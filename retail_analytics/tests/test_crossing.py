"""The crossing state machine is where the accuracy was lost; pin its behaviour."""

from __future__ import annotations

import numpy as np

from retail_analytics.config import CrossingConfig, DoorConfig
from retail_analytics.geometry import build_geometry, with_travel
from retail_analytics.pipeline.crossing import CrossingDetector


def make_detector(min_travel=55.0, **overrides):
    door = DoorConfig(point_a=(0, 500), point_b=(1920, 500), inside_point=(960, 200),
                      side_threshold=18.0, roi_padding=400)
    geometry = with_travel(build_geometry(door, 1920, 1080), min_travel)
    config = CrossingConfig(**overrides)
    return CrossingDetector(geometry, config), geometry


def walk(detector, track_id, ys, x=960, start_frame=0, now=1000.0, dt=0.04):
    """Feed a vertical walk at 25 fps; return the events it produced."""
    events = []
    for step, y in enumerate(ys):
        decision = detector.update(track_id, np.array([x, y], np.float32),
                                   start_frame + step, now=now + step * dt)
        if decision.event:
            events.append((start_frame + step, decision.event, decision.unmatched))
    return events


def test_walking_in_produces_one_entry():
    detector, _ = make_detector()
    # From below the line (outside, y large) to above it (inside, y small).
    events = walk(detector, 1, list(range(700, 250, -12)))
    assert [e[1] for e in events] == ["entry"]


def test_walking_out_produces_one_exit():
    detector, _ = make_detector()
    events = walk(detector, 1, list(range(250, 700, 12)))
    assert [e[1] for e in events] == ["exit"]
    assert events[0][2] is True, "an exit with no prior entry must be flagged"


def test_entry_then_exit_is_not_flagged():
    detector, _ = make_detector(cooldown_seconds=0.0)
    walk(detector, 1, list(range(700, 250, -12)))
    events = walk(detector, 1, list(range(250, 700, 12)), start_frame=100, now=1010.0)
    assert [e[1] for e in events] == ["exit"]
    assert events[0][2] is False


def test_jitter_in_the_doorway_produces_nothing():
    """The old sign-flip test fired on every one of these oscillations."""
    detector, _ = make_detector()
    jitter = [500 + int(14 * np.sin(step / 2.0)) for step in range(300)]
    assert walk(detector, 1, jitter) == []


def test_a_brand_new_track_cannot_immediately_emit():
    """A noise detection that appears mid-crossing must not log an event.

    This is the pattern that produced the run of `exit / passerby` rows in the
    old entrance_events.csv.
    """
    detector, _ = make_detector(min_track_age_frames=6)
    events = walk(detector, 1, [700, 690, 300, 290, 280])
    assert events == []


def test_a_box_that_only_twitches_past_both_thresholds_does_not_count():
    """The bbox bottom can jump when feet get occluded; that is not a crossing."""
    detector, _ = make_detector(min_travel=55.0)
    # +/-20 px clears the 18 px band on each side, but travels only 40 px total.
    assert walk(detector, 1, [520] * 10 + [480] * 10) == []


def test_a_real_walk_through_still_counts_with_the_travel_gate():
    detector, _ = make_detector(min_travel=55.0)
    assert [e[1] for e in walk(detector, 1, list(range(600, 380, -6)))] == ["entry"]


def test_cooldown_suppresses_a_rapid_second_event():
    detector, _ = make_detector(cooldown_seconds=5.0)
    walk(detector, 1, list(range(700, 250, -12)))          # entry around t=1000.8
    events = walk(detector, 1, list(range(250, 700, 12)), start_frame=100, now=1002.0)
    assert events == []


def test_the_same_event_fires_once_the_cooldown_expires():
    detector, _ = make_detector(cooldown_seconds=5.0)
    walk(detector, 1, list(range(700, 250, -12)))
    events = walk(detector, 1, list(range(250, 700, 12)), start_frame=100, now=1020.0)
    assert [e[1] for e in events] == ["exit"]


def test_two_tracks_are_independent():
    detector, _ = make_detector()
    walk(detector, 1, list(range(700, 250, -12)))
    events = walk(detector, 2, list(range(700, 250, -12)))
    assert [e[1] for e in events] == ["entry"]


def test_merge_carries_entry_history():
    detector, _ = make_detector()
    walk(detector, 7, list(range(700, 250, -12)))
    detector.merge(7, 9)
    assert detector.state(9).entered is True
    assert 7 not in detector.states


def test_prune_drops_stale_tracks():
    detector, _ = make_detector(track_ttl_frames=10)
    walk(detector, 1, [700, 690, 680])
    assert detector.prune(500) == [1]
    assert detector.states == {}
