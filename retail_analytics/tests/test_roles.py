from __future__ import annotations

import numpy as np

from retail_analytics.config import ClassifierConfig
from retail_analytics.pipeline.roles import RoleTracker


def crop(height=200, width=80, noise=True):
    image = np.zeros((height, width, 3), np.uint8)
    if noise:
        rng = np.random.default_rng(0)
        image[:] = rng.integers(0, 255, image.shape, dtype=np.uint8)
    return image


def full_mask(height=200, width=80):
    return np.full((height, width), 255, np.uint8)


def test_a_good_crop_passes_the_gate():
    tracker = RoleTracker(ClassifierConfig())
    quality = tracker.assess(crop(), full_mask(), (100, 100, 180, 300), (1000, 1000))
    assert quality.ok, quality.reason


def test_a_tiny_crop_is_rejected():
    tracker = RoleTracker(ClassifierConfig())
    quality = tracker.assess(crop(40, 20), full_mask(40, 20), (100, 100, 120, 140), (1000, 1000))
    assert not quality.ok and quality.reason == "too_small"


def test_a_border_clipped_crop_is_rejected():
    """Half a person is not something the classifier was ever trained on."""
    tracker = RoleTracker(ClassifierConfig())
    quality = tracker.assess(crop(), full_mask(), (0, 100, 80, 300), (1000, 1000))
    assert not quality.ok and quality.reason == "clipped"


def test_a_thin_mask_is_rejected():
    tracker = RoleTracker(ClassifierConfig())
    mask = np.zeros((200, 80), np.uint8)
    mask[:5, :5] = 255
    quality = tracker.assess(crop(), mask, (100, 100, 180, 300), (1000, 1000))
    assert not quality.ok and quality.reason == "mask_too_thin"


def test_a_flat_crop_is_rejected_as_blurred():
    tracker = RoleTracker(ClassifierConfig())
    quality = tracker.assess(crop(noise=False), full_mask(), (100, 100, 180, 300), (1000, 1000))
    assert not quality.ok and quality.reason == "blurred"


def test_role_locks_only_after_enough_confident_samples():
    config = ClassifierConfig(min_samples_to_lock=6, lock_confidence=0.90, ema_alpha=1.0)
    tracker = RoleTracker(config)
    for index in range(5):
        tracker.observe(1, 6.0, now=index * 10.0)
    assert tracker.state(1).locked is False, "must not lock on the first few samples"
    tracker.observe(1, 6.0, now=60.0)
    assert tracker.state(1).locked is True
    assert tracker.role(1) == "staff"


def test_an_ambiguous_track_never_locks():
    config = ClassifierConfig(min_samples_to_lock=3, lock_confidence=0.90, ema_alpha=0.5)
    tracker = RoleTracker(config)
    for index in range(20):
        tracker.observe(1, 0.05 if index % 2 else -0.05, now=index * 10.0)
    assert tracker.state(1).locked is False


def test_entered_makes_a_non_staff_track_a_customer():
    tracker = RoleTracker(ClassifierConfig())
    tracker.observe(1, -5.0)
    assert tracker.role(1) == "passerby"
    tracker.mark_entered(1)
    assert tracker.role(1) == "customer"


def test_merge_combines_evidence_by_sample_count():
    tracker = RoleTracker(ClassifierConfig(ema_alpha=1.0))
    tracker.observe(1, 4.0)
    tracker.observe(2, -4.0)
    tracker.observe(2, -4.0)
    tracker.observe(2, -4.0)
    tracker.merge(1, 2)
    assert 1 not in tracker.states
    assert tracker.states[2].samples == 4
    assert tracker.states[2].log_odds < 0
