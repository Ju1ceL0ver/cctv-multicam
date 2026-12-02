from __future__ import annotations

from retail_analytics.config import OccupancyConfig
from retail_analytics.pipeline.occupancy import OccupancyTracker


def test_entry_and_exit_move_the_count():
    tracker = OccupancyTracker(OccupancyConfig(), door_proximity_px=200)
    tracker.on_entry(1, "customer", now=0.0)
    assert tracker.customer_count() == 1
    tracker.on_exit(1)
    assert tracker.customer_count() == 0


def test_staff_are_counted_separately():
    tracker = OccupancyTracker(OccupancyConfig(), door_proximity_px=200)
    tracker.on_entry(1, "customer", now=0.0)
    tracker.on_entry(2, "staff", now=0.0)
    assert (tracker.customer_count(), tracker.staff_count()) == (1, 1)


def test_a_customer_deep_inside_is_not_expired_early():
    """Losing the track inside the shop is normal; it must not clear the count."""
    config = OccupancyConfig(presence_timeout_seconds=900, near_door_timeout_seconds=45)
    tracker = OccupancyTracker(config, door_proximity_px=200)
    tracker.on_entry(1, "customer", now=0.0)
    tracker.on_observation(1, "customer", distance=1200.0, now=1.0)   # far from the door
    assert tracker.expire(now=120.0) == []
    assert tracker.customer_count() == 1
    assert tracker.expire(now=1000.0) == [1]


def test_a_customer_lost_at_the_door_expires_quickly():
    config = OccupancyConfig(presence_timeout_seconds=900, near_door_timeout_seconds=45)
    tracker = OccupancyTracker(config, door_proximity_px=200)
    tracker.on_entry(1, "customer", now=0.0)
    tracker.on_observation(1, "customer", distance=30.0, now=1.0)     # right at the door
    assert tracker.expire(now=120.0) == [1]


def test_merge_keeps_one_presence():
    tracker = OccupancyTracker(OccupancyConfig(), door_proximity_px=200)
    tracker.on_entry(1, "customer", now=0.0)
    tracker.merge(1, 2)
    assert tracker.customer_ids() == [2]
    assert tracker.customer_count() == 1
