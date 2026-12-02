"""The live door model's input channels, the previous-people mask and the role crop."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'multicam'))
import door_model as S  # noqa: E402


def reference_channels(frames, bg, prev):
    import cv2
    grey = {k: cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.int16) for k, f in frames.items()}
    out = np.zeros((S.C, S.HP, S.W), np.uint8)
    out[:3, :S.H] = frames[0][:, :, ::-1].transpose(2, 0, 1)
    out[3:6, :S.H] = bg[:, :, ::-1].transpose(2, 0, 1)
    for c, k in enumerate(tuple(-k for k in S.PAST) + S.FUT, 6):
        out[c, :S.H] = np.clip(np.abs(grey[0] - grey[k]) * S.DIFF_GAIN, 0, 255).astype(np.uint8)
    out[-1, :S.H] = prev.astype(np.uint8) * 255
    return out


def test_gpu_channels_match_the_plain_recipe():
    torch = pytest.importorskip('torch')
    rng = np.random.default_rng(1)
    bg = rng.integers(0, 256, (S.H, S.W, 3), dtype=np.uint8)
    frames = {k: rng.integers(0, 256, (S.H, S.W, 3), dtype=np.uint8) for k in range(-5, 6)}
    prev = rng.integers(0, 2, (S.H, S.W), dtype=np.uint8)
    got = S.GPUChannels(bg, device='cpu')(frames, prev)
    want = torch.from_numpy(reference_channels(frames, bg, prev)).float()[None] / 255
    assert torch.equal(got, want)


def test_previous_mask_union_matches_individual_resizes():
    import cv2
    rng = np.random.default_rng(2)
    masks = [rng.integers(0, 2, (S.MH, S.MW), dtype=np.uint8) > 0 for _ in range(4)]
    original = np.zeros((S.H, S.W), np.uint8)
    for m in masks:
        original |= cv2.resize(m[:180].astype(np.uint8), (S.W, S.H), interpolation=cv2.INTER_NEAREST)
    assert np.array_equal(S.previous_union([(m,) for m in masks]), original)
    assert not S.previous_union([]).any()


def test_role_crop_greys_everything_outside_the_mask():
    img = np.full((100, 100, 3), 200, np.uint8)
    mask = np.zeros((100, 100), bool)
    mask[20:80, 40:60] = True
    crop = S.crop_masked(img, mask, (40, 20, 60, 80))
    assert crop is not None and (crop == S.GREY).any() and (crop == 200).any()
    assert S.crop_masked(img, mask, (40, 20, 44, 30)) is None
