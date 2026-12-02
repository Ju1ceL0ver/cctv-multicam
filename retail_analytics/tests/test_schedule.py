"""Operating-hours window: the gate that lets the pipeline fully release the
GPU outside working hours and come back on its own the next day."""

from __future__ import annotations

from datetime import datetime

import pytest

from retail_analytics.schedule import Window, parse_hours


def at(hour, minute=0, second=0):
    return datetime(2026, 8, 28, hour, minute, second)


# ---- same-day window (the requested 10-21 case) --------------------------

def test_inside_the_window():
    window = Window(10, 21)
    assert window.contains(at(10, 0, 0))       # the boundary itself counts
    assert window.contains(at(15))
    assert window.contains(at(20, 59, 59))


def test_outside_the_window():
    window = Window(10, 21)
    assert not window.contains(at(9, 59, 59))
    assert not window.contains(at(21, 0, 0))   # end is exclusive
    assert not window.contains(at(0))
    assert not window.contains(at(23, 59))


def test_next_start_today_before_opening():
    window = Window(10, 21)
    start = window.next_start(at(6))
    assert (start.hour, start.day) == (10, 28)


def test_next_start_rolls_to_tomorrow_once_past_it():
    window = Window(10, 21)
    start = window.next_start(at(22))
    assert (start.hour, start.day) == (10, 29)


def test_seconds_until_open_is_zero_inside_the_window():
    assert Window(10, 21).seconds_until_open(at(15)) == 0.0


def test_seconds_until_close_matches_the_remaining_time():
    remaining = Window(10, 21).seconds_until_close(at(20, 30))
    assert remaining == 1800.0


def test_seconds_until_close_is_zero_outside_the_window():
    assert Window(10, 21).seconds_until_close(at(23)) == 0.0


# ---- overnight window (wraps past midnight) -------------------------------

def test_an_overnight_window_wraps_past_midnight():
    window = Window(22, 6)
    assert window.contains(at(23))
    assert window.contains(at(2))
    assert not window.contains(at(12))
    assert not window.contains(at(6, 0, 0))    # end is still exclusive


def test_overnight_next_start_from_inside_a_gap_day():
    window = Window(22, 6)
    start = window.next_start(at(12))
    assert (start.hour, start.day) == (22, 28)


# ---- degenerate: start == end means always on -----------------------------

def test_equal_start_and_end_means_always_on():
    window = Window(10, 10)
    assert window.always_on
    for hour in (0, 5, 10, 15, 23):
        assert window.contains(at(hour))
    assert window.seconds_until_open(at(3)) == 0.0


# ---- CLI parsing -----------------------------------------------------------

def test_parse_hours_reads_hh_dash_hh():
    assert parse_hours("10-21") == (10, 21)
    assert parse_hours("22-6") == (22, 6)


def test_parse_hours_rejects_garbage():
    with pytest.raises(ValueError):
        parse_hours("not-a-window")
    with pytest.raises(ValueError):
        parse_hours("10")
    with pytest.raises(ValueError):
        parse_hours("10-25")
