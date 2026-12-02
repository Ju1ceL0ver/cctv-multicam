"""The heartbeat file: how a watchdog tells a live process from a hung one."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

from retail_analytics.config import AppConfig
from retail_analytics.types import local_now
from retail_analytics.pipeline.runner import RealtimeRunner


def make_runner(tmp_path):
    """A runner shell with no models loaded -- only the heartbeat is exercised."""
    runner = RealtimeRunner.__new__(RealtimeRunner)
    runner.config = AppConfig()
    runner.output_dir = tmp_path
    runner.started_at = time.monotonic() - 120
    runner.frame_index = 3000
    runner.inference_seconds = 100.0
    runner.events_emitted = 7
    runner._last_event_at = "2026-08-28T14:07:51+07:00"
    runner.source = SimpleNamespace(reconnects=2, dropped=41)
    runner.recorder = None
    runner.stitcher = SimpleNamespace(merges=5)
    runner.roles = SimpleNamespace(states={1: None, 2: None})
    runner.occupancy = SimpleNamespace(customer_count=lambda: 2, staff_count=lambda: 1)
    runner.crossing = SimpleNamespace(handovers=0)
    return runner


def read(tmp_path):
    return json.loads((tmp_path / "heartbeat.json").read_text(encoding="utf-8"))


def test_the_heartbeat_reports_what_a_watchdog_needs(tmp_path):
    make_runner(tmp_path)._write_heartbeat()
    beat = read(tmp_path)
    assert beat["status"] == "running"
    assert beat["frames"] == 3000
    assert beat["ai_fps"] == 30.0
    assert beat["events"] == 7
    assert beat["customers_inside"] == 2 and beat["staff_inside"] == 1
    assert beat["camera_reconnects"] == 2 and beat["frames_dropped"] == 41
    assert beat["pid"] > 0 and beat["uptime_seconds"] >= 120


def test_the_status_records_a_clean_shutdown(tmp_path):
    runner = make_runner(tmp_path)
    runner._write_heartbeat("stopped")
    assert read(tmp_path)["status"] == "stopped"


def test_the_file_is_replaced_atomically_and_leaves_no_temp(tmp_path):
    runner = make_runner(tmp_path)
    for _ in range(3):
        runner._write_heartbeat()
    assert (tmp_path / "heartbeat.json").is_file()
    assert not list(tmp_path.glob("*.tmp")), "a partial file must never be left behind"


def test_a_heartbeat_failure_never_reaches_the_analytics_loop(tmp_path):
    """A locked or missing directory must not end a multi-day run."""
    runner = make_runner(tmp_path)
    runner.output_dir = tmp_path / "does" / "not" / "exist"
    runner._write_heartbeat()          # must not raise


# ---- the frame-based gates translate into a wall-clock window -------------

def test_the_visibility_window_scales_with_the_achieved_framerate(tmp_path):
    """The crossing gates count FRAMES; a slow pipeline widens them in seconds."""
    runner = make_runner(tmp_path)
    runner.crossing = SimpleNamespace(handovers=0)

    runner.frame_index, runner.inference_seconds = 2500, 100.0     # 25 fps
    fast = runner._minimum_visible_seconds()
    runner.frame_index, runner.inference_seconds = 500, 100.0      # 5 fps
    slow = runner._minimum_visible_seconds()

    assert fast < 0.3, "at 25 fps a brisk walker is sampled plenty"
    assert slow > 1.0, "at 5 fps the same walk can pass uncounted"
    assert slow == fast * 5


def test_the_window_is_reported_in_the_heartbeat(tmp_path):
    runner = make_runner(tmp_path)
    runner.crossing = SimpleNamespace(handovers=3)
    runner._write_heartbeat()
    beat = read(tmp_path)
    assert beat["min_visible_seconds"] > 0
    assert beat["handovers"] == 3


# ---- operating hours: the in-loop check that frees the GPU on schedule ---

def test_no_operating_window_never_ends_the_run(tmp_path):
    runner = make_runner(tmp_path)
    runner.config.runtime.operating_hours_enabled = False
    window, tz = runner._build_operating_window()
    assert window is None
    assert runner._operating_hours_ended(window, tz) is False


def test_inside_the_configured_hours_the_run_continues(tmp_path):
    runner = make_runner(tmp_path)
    runner.config.runtime.operating_hours_enabled = True
    runner.config.runtime.operating_start_hour = 0
    runner.config.runtime.operating_end_hour = 0        # always_on: any real clock time passes
    window, tz = runner._build_operating_window()
    assert runner._operating_hours_ended(window, tz) is False


def test_outside_the_configured_hours_the_run_ends(tmp_path):
    """A window that cannot possibly contain 'now' -- proves the check fires."""
    runner = make_runner(tmp_path)
    runner.config.runtime.operating_hours_enabled = True
    now = local_now()
    # A one-hour window starting two hours from now can never contain "now".
    runner.config.runtime.operating_start_hour = (now.hour + 2) % 24
    runner.config.runtime.operating_end_hour = (now.hour + 3) % 24
    window, tz = runner._build_operating_window()
    assert runner._operating_hours_ended(window, tz) is True
