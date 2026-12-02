"""Argument-handling in scripts/run_live.py that must not regress.

Root cause pinned here: the pre-flight wait for operating hours already
exempted a --source replay ("must run whenever it is asked to"), but the
runner's in-loop check applied unconditionally to whatever config it was
handed -- it has no notion of camera vs. file. A closed window silently cut a
file replay short after a couple of frames, contradicting the documented
promise: verified live against the real camera-recording pipeline before the
fix (it stopped after 0 frames with a closed window), and fixed by having
`build_config` disable the flag entirely for a replay, checked here.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "run_live.py"


def load_run_live():
    spec = importlib.util.spec_from_file_location("run_live_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse(module, argv):
    old_argv = sys.argv
    sys.argv = ["run_live.py", *argv]
    try:
        return module.parse_args()
    finally:
        sys.argv = old_argv


def test_a_source_replay_disables_operating_hours_even_if_requested():
    """The exact bug: --source clip.avi --hours 20-21 must not be gated."""
    module = load_run_live()
    args = parse(module, ["--source", "clip.avi", "--hours", "20-21"])
    config = module.build_config(args)
    assert config.runtime.operating_hours_enabled is False


def test_hours_is_applied_when_there_is_no_source():
    module = load_run_live()
    args = parse(module, ["--hours", "10-21"])
    config = module.build_config(args)
    assert config.runtime.operating_hours_enabled is True
    assert (config.runtime.operating_start_hour, config.runtime.operating_end_hour) == (10, 21)


def test_without_hours_operating_hours_stay_off():
    module = load_run_live()
    args = parse(module, [])
    config = module.build_config(args)
    assert config.runtime.operating_hours_enabled is False


def test_a_malformed_hours_argument_is_rejected():
    import pytest
    module = load_run_live()
    args = parse(module, ["--hours", "not-a-window"])
    with pytest.raises(ValueError):
        module.build_config(args)


def test_test_mode_forces_snapshots_on_so_the_crm_card_has_images():
    module = load_run_live()
    args = parse(module, ["--test-mode"])
    config = module.build_config(args)
    assert config.crm.dry_run is True
    assert config.snapshots.mode == "both"
    assert config.recording.mode == "off"


def test_crm_url_supplies_a_mock_token_so_a_local_test_needs_no_real_one():
    module = load_run_live()
    args = parse(module, ["--crm-url", "http://127.0.0.1:8770"])
    config = module.build_config(args)
    assert config.crm.enabled is True
    assert config.crm.base_url == "http://127.0.0.1:8770"
    assert config.crm.token
