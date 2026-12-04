"""Config mistakes that would otherwise fail silently at runtime."""

from __future__ import annotations

import pytest

from retail_analytics.config import AppConfig, load_config, validate


def test_yaml_bare_off_is_normalised_not_silently_wrong():
    """YAML 1.1 reads `mode: off` as the boolean False.

    Every `mode == "off"` check would then miss, and `mode in ("occupancy",...)`
    would be False too -- so recording would be off by accident rather than by
    configuration. Normalise it instead of letting the coincidence stand.
    """
    config = AppConfig()
    config.recording.mode = False
    assert validate(config).recording.mode == "off"


def test_an_unknown_recording_mode_is_rejected_loudly():
    config = AppConfig()
    config.recording.mode = "occupency"          # typo
    with pytest.raises(ValueError, match="expected one of"):
        validate(config)


def test_an_unknown_snapshot_mode_is_rejected():
    config = AppConfig()
    config.snapshots.mode = "yes"
    with pytest.raises(ValueError):
        validate(config)


def test_the_shipped_config_is_valid_and_bounds_its_own_disk_use():
    config = load_config()
    # "occupancy": record only while a customer is inside -- footage worth
    # annotating later, not an empty shop -- and never unbounded.
    assert config.recording.mode == "occupancy"
    assert config.recording.retention_max_days > 0 or config.recording.retention_max_gigabytes > 0, \
        "recording is on by default, so a retention limit must be too"
    assert config.snapshots.mode == "both", "the CRM card needs both images"


def test_a_useless_travel_gate_is_warned_about(caplog):
    """min_travel_px below 2 * side_threshold can never reject anything."""
    config = AppConfig()
    config.door.side_threshold = 30.0
    config.crossing.min_travel_px = 40.0
    with caplog.at_level("WARNING"):
        validate(config)
    assert "travel gate will never reject" in caplog.text


def test_a_sane_travel_gate_is_not_warned_about(caplog):
    config = AppConfig()
    with caplog.at_level("WARNING"):
        validate(config)
    assert "travel gate" not in caplog.text
