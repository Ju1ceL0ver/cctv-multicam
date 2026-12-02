"""Assemble reviewed annotations into an Ultralytics-ready YOLO dataset.

Only frames with a label file are exported -- that is the definition of
"reviewed" used throughout this package, and an unreviewed frame's leftover
model suggestion must never leak into training as if it were ground truth.

The split is by **group** (one harvested video, or one camera-day), the same
principle as ``training/data.py``'s leak-free split for the classifier:
consecutive frames from one clip are near-duplicates, so splitting at the
frame level would put a person on both sides of train/val and inflate the
validation score.
"""

from __future__ import annotations

import logging
import random
import shutil
from collections import defaultdict
from pathlib import Path

import yaml

LOGGER = logging.getLogger(__name__)


def reviewed_pairs(root: Path) -> list[tuple[str, str]]:
    """(group, stem) for every frame that has a label file, reviewed or not."""
    labels_root = root / "labels"
    pairs = []
    if labels_root.is_dir():
        for group_dir in sorted(labels_root.iterdir()):
            if not group_dir.is_dir():
                continue
            for label_path in sorted(group_dir.glob("*.txt")):
                pairs.append((group_dir.name, label_path.stem))
    return pairs


def group_split(pairs: list[tuple[str, str]], val_fraction: float = 0.2,
                seed: int = 42) -> tuple[list, list]:
    groups = sorted({group for group, _ in pairs})
    if len(groups) == 1:
        LOGGER.warning("only one group (%s): the val split will share its footage "
                       "with train -- add another harvested video before trusting "
                       "any validation number", groups[0])
        return pairs, pairs
    rng = random.Random(seed)
    shuffled = groups[:]
    rng.shuffle(shuffled)
    target = max(1, round(len(groups) * val_fraction))
    val_groups = set(shuffled[:target])
    train = [p for p in pairs if p[0] not in val_groups]
    val = [p for p in pairs if p[0] in val_groups]
    if not train or not val:
        raise RuntimeError(f"split produced an empty side; groups={groups}")
    return train, val


def export_dataset(root: Path, output: Path, val_fraction: float = 0.2,
                   seed: int = 42, class_names: tuple[str, ...] = ("person",),
                   link: bool = True) -> dict:
    root, output = Path(root), Path(output)
    pairs = reviewed_pairs(root)
    if not pairs:
        raise RuntimeError(f"no reviewed frames under {root / 'labels'}; "
                           f"run scripts/run_annotator.py and save at least one frame")

    train_pairs, val_pairs = group_split(pairs, val_fraction, seed)

    for split, split_pairs in (("train", train_pairs), ("val", val_pairs)):
        image_dir = output / "images" / split
        label_dir = output / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for group, stem in split_pairs:
            name = f"{group}__{stem}"
            source_image = root / "images" / group / f"{stem}.jpg"
            source_label = root / "labels" / group / f"{stem}.txt"
            target_image = image_dir / f"{name}.jpg"
            target_label = label_dir / f"{name}.txt"
            _place(source_image, target_image, link)
            _place(source_label, target_label, link)

    data_yaml = output / "data.yaml"
    data_yaml.write_text(yaml.safe_dump({
        "path": str(output.resolve()),
        "train": "images/train", "val": "images/val",
        "names": {i: name for i, name in enumerate(class_names)},
    }, sort_keys=False), encoding="utf-8")

    by_group = defaultdict(int)
    for group, _ in pairs:
        by_group[group] += 1
    summary = {"total_frames": len(pairs), "train_frames": len(train_pairs),
              "val_frames": len(val_pairs), "groups": dict(by_group),
              "train_groups": sorted({g for g, _ in train_pairs}),
              "val_groups": sorted({g for g, _ in val_pairs}),
              "data_yaml": str(data_yaml)}
    LOGGER.info("exported %d train / %d val frames (%d groups) -> %s",
               len(train_pairs), len(val_pairs), len(by_group), output)
    return summary


def _place(source: Path, target: Path, link: bool) -> None:
    if not source.exists():
        # A label with no matching image is a bug elsewhere, not something to
        # paper over here.
        raise FileNotFoundError(f"expected {source} alongside {target.name}")
    if target.exists():
        target.unlink()
    if link:
        try:
            import os
            os.link(source, target)
            return
        except OSError:
            pass
    shutil.copy2(source, target)
