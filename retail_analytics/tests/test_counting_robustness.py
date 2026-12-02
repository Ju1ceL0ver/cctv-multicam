"""The core requirement: a person went in, a person went out — counted, always.

Identity is a layer on top. These tests deliberately break the tracker in the
ways it really breaks (a new id every few frames, an id switch in the middle of
a crossing, a person who is only ever seen leaving) and assert the count is
still right.
"""

from __future__ import annotations

import numpy as np

from retail_analytics.config import CrossingConfig, DoorConfig, OccupancyConfig
from retail_analytics.geometry import build_geometry, with_travel
from retail_analytics.pipeline.crossing import CrossingDetector
from retail_analytics.pipeline.occupancy import OccupancyTracker


def make_detector(**overrides):
    door = DoorConfig(point_a=(0, 500), point_b=(1920, 500), inside_point=(960, 200),
                      side_threshold=18.0, roi_padding=400)
    geometry = with_travel(build_geometry(door, 1920, 1080), 55.0)
    return CrossingDetector(geometry, CrossingConfig(**overrides))


def walk(detector, ys, ids, x=960, start_frame=0, now=1000.0, dt=0.04):
    """Feed a walk where `ids` gives the track id reported for each frame."""
    events = []
    for step, (y, track_id) in enumerate(zip(ys, ids)):
        frame = start_frame + step
        detector.begin_frame({track_id}, frame)      # exactly one track visible
        decision = detector.update(track_id, np.array([x, y], np.float32),
                                   frame, now=now + step * dt)
        if decision.event:
            events.append((decision.event, decision.unmatched))
    return events


APPROACH = list(range(700, 250, -12))          # outside -> inside
DEPART = list(range(250, 700, 12))             # inside -> outside


# ---- identity churn ------------------------------------------------------

def test_an_id_switch_mid_crossing_still_counts_the_entry():
    """The failure this was written for.

    Without handover the successor starts with no committed side and zero age,
    so both the side-change test and the minimum-age test reject it and the
    entry is lost outright — not merely flagged.
    """
    detector = make_detector()
    ids = [1] * 20 + [2] * (len(APPROACH) - 20)      # id changes as they cross
    assert [e[0] for e in walk(detector, APPROACH, ids)] == ["entry"]
    assert detector.handovers >= 1


def test_a_new_id_every_few_frames_still_counts_exactly_one_entry():
    detector = make_detector()
    ids = [1 + step // 4 for step in range(len(APPROACH))]     # a new id every 4 frames
    assert [e[0] for e in walk(detector, APPROACH, ids)] == ["entry"]


def test_handover_does_not_invent_events_for_a_stationary_crowd():
    detector = make_detector()
    ids = [1 + step // 3 for step in range(60)]
    assert walk(detector, [700] * 60, ids) == []


def test_a_person_far_away_does_not_inherit_the_crossing_state():
    """Handover is spatial: a different person elsewhere must not adopt it."""
    detector = make_detector(min_track_age_frames=0)
    walk(detector, APPROACH[:20], [1] * 20)
    # Someone at the other end of the frame appears as a new id.
    detector.begin_frame({99}, 40)
    decision = detector.update(99, np.array([100, 700], np.float32), 40, now=1002.0)
    assert decision.event is None
    assert detector.handovers == 0


def test_handover_expires_so_an_unrelated_person_does_not_inherit_it():
    detector = make_detector(handover_max_gap_frames=10)
    walk(detector, APPROACH[:20], [1] * 20)
    for frame in range(20, 60):
        detector.begin_frame(set(), frame)
    detector.begin_frame({50}, 61)
    detector.update(50, np.array([960, 470], np.float32), 61, now=1005.0)
    assert detector.handovers == 0


def test_handover_can_be_switched_off():
    detector = make_detector(handover_enabled=False)
    ids = [1] * 20 + [2] * (len(APPROACH) - 20)
    assert walk(detector, APPROACH, ids) == []      # the old, broken behaviour


# ---- exits we never saw enter -------------------------------------------

def test_an_exit_is_reported_even_with_no_matching_entry():
    detector = make_detector()
    events = walk(detector, DEPART, [1] * len(DEPART))
    assert events == [("exit", True)], "reported, and flagged as unmatched"


def test_a_full_visit_counts_one_in_and_one_out_despite_churn():
    detector = make_detector(cooldown_seconds=0.0)
    walk(detector, APPROACH, [1] * len(APPROACH))
    # They wander the shop for a while and come back under a different id.
    for frame in range(len(APPROACH), len(APPROACH) + 200):
        detector.begin_frame(set(), frame)
    events = walk(detector, DEPART, [77] * len(DEPART),
                  start_frame=400, now=1100.0)
    assert [e[0] for e in events] == ["exit"]


# ---- occupancy -----------------------------------------------------------

def make_occupancy():
    return OccupancyTracker(OccupancyConfig(), door_proximity_px=200)


def test_net_counting_is_indifferent_to_identity():
    occupancy = make_occupancy()
    for track_id in (1, 2, 3):
        occupancy.on_entry(track_id, "customer", now=0.0)
    # All three leave under ids we never saw enter.
    for track_id in (91, 92, 93):
        occupancy.on_exit(track_id, "customer")
    assert occupancy.net_customers() == 0
    assert occupancy.customer_count() == 0, "the shop is empty and must read empty"


def test_an_unmatched_exit_decrements_the_count():
    """The old behaviour dropped these, so the count only ever grew."""
    occupancy = make_occupancy()
    occupancy.on_entry(1, "customer", now=0.0)
    occupancy.on_exit(999, "customer")
    assert occupancy.net_customers() == 0


def test_the_count_never_goes_negative():
    occupancy = make_occupancy()
    for track_id in range(5):
        occupancy.on_exit(track_id, "customer")
    assert occupancy.net_customers() == 0 and occupancy.customer_count() == 0


def test_losing_a_tracked_id_does_not_make_the_shop_look_emptier():
    occupancy = make_occupancy()
    occupancy.on_entry(1, "customer", now=0.0)
    occupancy.on_entry(2, "customer", now=0.0)
    occupancy.inside.pop(2)                     # identity lost, person still there
    assert occupancy.tracked_customer_count() == 1
    assert occupancy.customer_count() == 2, "net is authoritative"


def test_lingering_ids_do_not_keep_an_empty_shop_looking_busy():
    """The mirror case: ids outlive their owners, net says the shop is empty."""
    occupancy = make_occupancy()
    for track_id in (1, 2):
        occupancy.on_entry(track_id, "customer", now=0.0)
    occupancy.on_exit(81, "customer")
    occupancy.on_exit(82, "customer")
    assert occupancy.tracked_customer_count() == 2      # ghosts, not yet expired
    assert occupancy.customer_count() == 0


def test_staff_are_counted_on_their_own_ledger():
    occupancy = make_occupancy()
    occupancy.on_entry(1, "staff", now=0.0)
    occupancy.on_entry(2, "customer", now=0.0)
    occupancy.on_exit(1, "staff")
    assert occupancy.net_staff() == 0
    assert occupancy.net_customers() == 1


def test_a_camera_reconnect_does_not_empty_the_shop():
    """reset() clears tracked ids; the people are still physically inside."""
    occupancy = make_occupancy()
    occupancy.on_entry(1, "customer", now=0.0)
    occupancy.on_entry(2, "customer", now=0.0)
    occupancy.reset()
    assert occupancy.customer_count() == 2
