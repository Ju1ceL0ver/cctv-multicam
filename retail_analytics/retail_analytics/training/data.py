"""Dataset assembly with a LEAK-FREE split.

The original ``train.py`` used ``train_test_split(..., shuffle=True)`` over
individual crops.  Crops come from consecutive video frames, so the same person,
in the same clothes, under the same light, appeared in both halves.  The
reported 96.9% test accuracy measured memorisation, not generalisation -- which
is exactly why live ``staff_probability`` collapsed to ~0.002 for everybody
including real staff.

Filenames carry the provenance needed to fix this::

    cam1_2026-06-23_12-49-18__vhash_33786cab__t_...__f_000000742__bbox_...__det_00.jpg
    cam1__ts_2026-08-02T10-00-29-993+0700__sha256_731f2a72__bbox_...__det_00.jpg

``sample_group`` extracts ``(camera, capture-session)`` from either form, and the
split keeps every crop from one group on one side of the line.  The resulting
number is much lower and much more honest.
"""

from __future__ import annotations

import logging
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

LOGGER = logging.getLogger(__name__)

ORIGINAL_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MASK_EXTENSIONS = {".png"}

CLASS_NAMES = {0: "customer", 1: "staff"}

# cam1_2026-06-23_12-49-18__vhash_xxxx...  (crops cut from a video file)
_VIDEO_RE = re.compile(r"^(?P<camera>cam\d+)_(?P<session>\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})__vhash")
# cam1__ts_2026-08-02T10-00-29-993+0700__sha256_...  (RTSP snapshots)
_SNAPSHOT_RE = re.compile(r"^(?P<camera>cam\d+)__ts_(?P<session>\d{4}-\d{2}-\d{2})T")


@dataclass(frozen=True)
class Sample:
    original: Path
    mask: Path
    label: int
    group: str

    @property
    def class_name(self) -> str:
        return CLASS_NAMES[self.label]


def sample_group(name: str) -> str:
    """A group is one capture session on one camera -- the unit that must not split."""
    for pattern in (_VIDEO_RE, _SNAPSHOT_RE):
        match = pattern.match(name)
        if match:
            return f"{match.group('camera')}/{match.group('session')}"
    return f"unknown/{name[:24]}"


def _index_by_stem(directory: Path, extensions: set[str]) -> dict[str, Path]:
    files: dict[str, Path] = {}
    if not directory.is_dir():
        LOGGER.warning("missing directory: %s", directory)
        return files
    for path in directory.iterdir():
        if path.suffix.lower() not in extensions or path.name.startswith("."):
            continue
        # The labelling tools emit "<stem>__dup_001.png" when a mask collides.
        # Keying on the base stem lets those masks pair with their original
        # instead of being silently discarded (693 of them were, in demo_cctv).
        files.setdefault(re.sub(r"__dup_\d+$", "", path.stem), path)
    return files


def collect_samples(dataset_root: Path) -> list[Sample]:
    dataset_root = Path(dataset_root)
    samples: list[Sample] = []
    for label, class_name in CLASS_NAMES.items():
        originals = _index_by_stem(dataset_root / class_name / "original", ORIGINAL_EXTENSIONS)
        masks = _index_by_stem(dataset_root / class_name / "masked", MASK_EXTENSIONS)
        paired = sorted(set(originals) & set(masks))
        LOGGER.info("%s: %d pairs (%d originals without a mask, %d masks without an original)",
                    class_name, len(paired),
                    len(set(originals) - set(masks)), len(set(masks) - set(originals)))
        samples.extend(Sample(originals[stem], masks[stem], label,
                              sample_group(originals[stem].name)) for stem in paired)
    if not samples:
        raise RuntimeError(f"No original+mask pairs under {dataset_root}")
    counts = Counter(s.label for s in samples)
    if len(counts) != 2:
        raise RuntimeError(f"Both classes are required, got {counts}")
    return samples


def group_split(samples: list[Sample], test_size: float = 0.25,
                seed: int = 42, holdout_groups: list[str] | None = None
                ) -> tuple[list[Sample], list[Sample]]:
    """Split by capture session so no person appears on both sides.

    Groups are assigned greedily to whichever side is further from its target
    class balance, which keeps both classes present in the test set even though
    per-group class ratios are wildly uneven (cam2 is staff-heavy, cam1 is
    customer-heavy).
    """
    by_group: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        by_group[sample.group].append(sample)

    if holdout_groups:
        wanted = set(holdout_groups)
        test = [s for s in samples if s.group in wanted]
        train = [s for s in samples if s.group not in wanted]
        if not test:
            raise RuntimeError(f"No samples in holdout groups {sorted(wanted)}; "
                               f"available: {sorted(by_group)}")
        _report(train, test, by_group)
        return train, test

    target = len(samples) * test_size
    groups = sorted(by_group, key=lambda g: len(by_group[g]), reverse=True)
    random.Random(seed).shuffle(groups)
    groups.sort(key=lambda g: len(by_group[g]), reverse=True)

    test_groups: set[str] = set()
    test_count = 0
    test_labels: Counter = Counter()
    for group in groups:
        members = by_group[group]
        if test_count >= target:
            break
        # Prefer a group that improves the minority-class presence in test.
        minority = min(CLASS_NAMES, key=lambda label: test_labels[label])
        has_minority = any(s.label == minority for s in members)
        if test_count + len(members) <= target * 1.35 or has_minority:
            test_groups.add(group)
            test_count += len(members)
            test_labels.update(s.label for s in members)

    if not test_groups:
        test_groups = {groups[-1]}
    train = [s for s in samples if s.group not in test_groups]
    test = [s for s in samples if s.group in test_groups]
    if not train or not test:
        raise RuntimeError("Group split produced an empty side; add more capture sessions")
    _report(train, test, by_group)
    return train, test


def _report(train: list[Sample], test: list[Sample], by_group: dict) -> None:
    LOGGER.info("groups: %d total", len(by_group))
    for name, subset in (("train", train), ("test", test)):
        counts = Counter(s.class_name for s in subset)
        LOGGER.info("  %-5s %5d samples  %-42s  groups=%s", name, len(subset), dict(counts),
                    sorted({s.group for s in subset}))
    overlap = {s.group for s in train} & {s.group for s in test}
    if overlap:
        raise AssertionError(f"Group leaked across the split: {overlap}")
