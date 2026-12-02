"""Assembling reviewed frames into a leak-free Ultralytics dataset."""

from __future__ import annotations

import yaml

from retail_analytics.annotate.export import export_dataset, group_split, reviewed_pairs


def seed_group(root, group, frames, labelled=True):
    image_dir = root / "images" / group
    label_dir = root / "labels" / group
    image_dir.mkdir(parents=True, exist_ok=True)
    for i in range(frames):
        stem = f"{i:04d}"
        (image_dir / f"{stem}.jpg").write_bytes(b"\xff\xd8\xff" + b"0" * 64)
        if labelled:
            label_dir.mkdir(parents=True, exist_ok=True)
            (label_dir / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.3\n", encoding="utf-8")


def test_only_reviewed_frames_are_exported(tmp_path):
    root = tmp_path / "annotate"
    seed_group(root, "cam1_a", 3, labelled=True)
    seed_group(root, "cam1_b", 2, labelled=False)     # harvested but never reviewed
    pairs = reviewed_pairs(root)
    assert len(pairs) == 3
    assert all(g == "cam1_a" for g, _ in pairs)


def test_split_keeps_every_group_on_one_side(tmp_path):
    root = tmp_path / "annotate"
    for i in range(6):
        seed_group(root, f"cam1_g{i}", 3, labelled=True)
    pairs = reviewed_pairs(root)
    train, val = group_split(pairs, val_fraction=0.34, seed=1)
    train_groups, val_groups = {g for g, _ in train}, {g for g, _ in val}
    assert not (train_groups & val_groups)
    assert train_groups and val_groups


def test_a_single_group_warns_and_reuses_itself(tmp_path):
    root = tmp_path / "annotate"
    seed_group(root, "only_group", 4, labelled=True)
    pairs = reviewed_pairs(root)
    train, val = group_split(pairs)
    assert train == pairs and val == pairs


def test_export_writes_a_valid_ultralytics_layout(tmp_path):
    root = tmp_path / "annotate"
    output = tmp_path / "dataset"
    for i in range(4):
        seed_group(root, f"cam1_g{i}", 3, labelled=True)
    summary = export_dataset(root, output, val_fraction=0.25, seed=2)

    assert summary["train_frames"] + summary["val_frames"] == summary["total_frames"] == 12
    assert (output / "images" / "train").is_dir()
    assert (output / "images" / "val").is_dir()
    assert len(list((output / "images" / "train").glob("*.jpg"))) == summary["train_frames"]
    assert len(list((output / "labels" / "train").glob("*.txt"))) == summary["train_frames"]

    data = yaml.safe_load((output / "data.yaml").read_text(encoding="utf-8"))
    assert data["names"] == {0: "person"}
    assert data["train"] == "images/train" and data["val"] == "images/val"


def test_exported_filenames_carry_the_group_so_they_cannot_collide(tmp_path):
    root = tmp_path / "annotate"
    output = tmp_path / "dataset"
    seed_group(root, "cam1_a", 1, labelled=True)
    seed_group(root, "cam2_a", 1, labelled=True)      # same stem "0000", different group
    export_dataset(root, output, val_fraction=0.5, seed=1)
    names = {p.name for p in output.rglob("*.jpg")}
    assert len(names) == 2


def test_export_with_no_reviewed_frames_raises(tmp_path):
    import pytest
    root = tmp_path / "annotate"
    seed_group(root, "cam1_a", 3, labelled=False)
    with pytest.raises(RuntimeError):
        export_dataset(root, tmp_path / "dataset")


def test_a_label_without_its_image_raises_rather_than_silently_skipping(tmp_path):
    import pytest
    root = tmp_path / "annotate"
    seed_group(root, "cam1_a", 2, labelled=True)
    (root / "images" / "cam1_a" / "0001.jpg").unlink()
    with pytest.raises(FileNotFoundError):
        export_dataset(root, tmp_path / "dataset")
