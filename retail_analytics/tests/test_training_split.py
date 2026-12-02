"""The split fix: no capture session may appear on both sides."""

from __future__ import annotations

from pathlib import Path

import pytest

from retail_analytics.training.data import Sample, group_split, sample_group


def test_group_is_extracted_from_a_video_crop_name():
    name = ("cam1_2026-06-23_12-49-18__vhash_33786cab__t_00-00-29-664"
            "__f_000000742__bbox_0822-0147-0947-0449__det_00.jpg")
    assert sample_group(name) == "cam1/2026-06-23_12-49-18"


def test_group_is_extracted_from_a_snapshot_crop_name():
    name = ("cam2__ts_2026-08-02T10-00-29-993+0700__sha256_731f2a7230aa"
            "__bbox_0249-0266-0404-0535__det_00.jpg")
    assert sample_group(name) == "cam2/2026-08-02"


def make_samples():
    samples = []
    for day in range(1, 7):
        group = f"cam1/2026-08-0{day}"
        for index in range(40):
            label = 1 if index % 3 == 0 else 0
            samples.append(Sample(Path(f"{group}-{index}.jpg"),
                                  Path(f"{group}-{index}.png"), label, group))
    return samples


def test_no_group_appears_on_both_sides():
    train, test = group_split(make_samples(), test_size=0.25, seed=1)
    assert not ({s.group for s in train} & {s.group for s in test})
    assert train and test


def test_both_classes_survive_in_the_test_half():
    _, test = group_split(make_samples(), test_size=0.25, seed=1)
    assert {s.label for s in test} == {0, 1}


def test_explicit_holdout_groups_are_honoured():
    train, test = group_split(make_samples(), holdout_groups=["cam1/2026-08-03"])
    assert {s.group for s in test} == {"cam1/2026-08-03"}
    assert "cam1/2026-08-03" not in {s.group for s in train}


def test_an_unknown_holdout_group_is_an_error():
    with pytest.raises(RuntimeError):
        group_split(make_samples(), holdout_groups=["cam9/nope"])


def test_a_single_group_cannot_be_split():
    samples = [Sample(Path(f"a{i}.jpg"), Path(f"a{i}.png"), i % 2, "cam1/only")
               for i in range(20)]
    with pytest.raises(RuntimeError):
        group_split(samples, test_size=0.25)
