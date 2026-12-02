"""build_train_kwargs -- pure logic, no torch, no GPU needed."""

from __future__ import annotations

from pathlib import Path

from retail_analytics.annotate.train_detector import DetectorTrainConfig, build_train_kwargs


def test_relative_paths_resolve_against_the_repo_root():
    # Compared as Path objects, not strings: str(Path(...)) uses "\\" on
    # Windows even for a posix-looking root, which is correct, not a bug.
    root = Path("/repo")
    config = DetectorTrainConfig(dataset_yaml="data/x/data.yaml", output_dir="runs/y")
    kwargs = build_train_kwargs(config, root)
    assert Path(kwargs["data"]) == root / "data/x/data.yaml"
    assert Path(kwargs["project"]) == root / "runs/y"


def test_absolute_paths_are_left_alone():
    # A real absolute path derived from this file, so it is genuinely absolute
    # on both POSIX and Windows without invoking resolve()'s cwd-sensitivity.
    elsewhere = Path(__file__).resolve().parent / "elsewhere"
    config = DetectorTrainConfig(dataset_yaml=str(elsewhere / "data.yaml"),
                                 output_dir=str(elsewhere / "runs"))
    kwargs = build_train_kwargs(config, Path("/repo"))
    assert Path(kwargs["data"]) == elsewhere / "data.yaml"
    assert Path(kwargs["project"]) == elsewhere / "runs"
    # Confirms /repo was genuinely NOT prepended.
    assert "repo" not in Path(kwargs["data"]).parts


def test_single_cls_defaults_true_for_a_person_only_dataset():
    kwargs = build_train_kwargs(DetectorTrainConfig(), Path("/repo"))
    assert kwargs["single_cls"] is True


def test_an_empty_device_is_omitted_so_ultralytics_auto_selects():
    kwargs = build_train_kwargs(DetectorTrainConfig(device=""), Path("/repo"))
    assert "device" not in kwargs


def test_an_explicit_device_is_passed_through():
    kwargs = build_train_kwargs(DetectorTrainConfig(device="cpu"), Path("/repo"))
    assert kwargs["device"] == "cpu"


def test_hyperparameters_flow_through_unchanged():
    config = DetectorTrainConfig(epochs=42, imgsz=1280, batch=4, lr0=0.005)
    kwargs = build_train_kwargs(config, Path("/repo"))
    assert (kwargs["epochs"], kwargs["imgsz"], kwargs["batch"], kwargs["lr0"]) == (42, 1280, 4, 0.005)
