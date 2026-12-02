"""Recordings must never grow past what the retention settings allow."""

from __future__ import annotations

from datetime import datetime, timedelta

from retail_analytics.recording.retention import (prune_flat_recordings,
                                                   prune_session_directories)


def make_day_dir(root, day: str, files: int = 2, size: int = 1024):
    directory = root / "sessions" / day
    directory.mkdir(parents=True, exist_ok=True)
    for i in range(files):
        (directory / f"{i:03d}.mp4").write_bytes(b"0" * size)
    return directory


def make_flat_file(root, day: str, size: int = 1024, name_suffix: str = "a"):
    directory = root / "recordings"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{day}_120000_{name_suffix}_raw.mp4"
    path.write_bytes(b"0" * size)
    return path


TODAY = datetime.now().strftime("%Y%m%d")


def days_ago(n: int) -> str:
    return (datetime.now() - timedelta(days=n)).strftime("%Y%m%d")


# ---- session directories --------------------------------------------------

def test_days_older_than_the_limit_are_removed(tmp_path):
    make_day_dir(tmp_path, days_ago(30))
    make_day_dir(tmp_path, TODAY)
    result = prune_session_directories(tmp_path / "sessions", max_days=7, max_gigabytes=0)
    assert result["removed_days"] == 1
    assert not (tmp_path / "sessions" / days_ago(30)).exists()
    assert (tmp_path / "sessions" / TODAY).exists()


def test_today_is_never_removed_by_the_day_limit(tmp_path):
    make_day_dir(tmp_path, TODAY)
    result = prune_session_directories(tmp_path / "sessions", max_days=0, max_gigabytes=0)
    assert result["removed_days"] == 0
    assert (tmp_path / "sessions" / TODAY).exists()


def test_the_size_cap_drops_the_oldest_day_first(tmp_path):
    for offset in (3, 2, 1):
        make_day_dir(tmp_path, days_ago(offset), files=2, size=200_000)   # ~400 KB/day
    make_day_dir(tmp_path, TODAY, files=2, size=200_000)
    prune_session_directories(tmp_path / "sessions", max_days=0, max_gigabytes=0.001)
    remaining = sorted(p.name for p in (tmp_path / "sessions").iterdir())
    assert days_ago(3) not in remaining
    assert TODAY in remaining, "today must survive even under the size cap"


def test_today_is_never_removed_by_the_size_cap_even_if_it_alone_exceeds_it(tmp_path):
    make_day_dir(tmp_path, TODAY, files=5, size=500_000)
    result = prune_session_directories(tmp_path / "sessions", max_days=0, max_gigabytes=0.0001)
    assert (tmp_path / "sessions" / TODAY).exists()
    assert result["removed_days"] == 0


def test_zero_limits_disable_pruning_entirely(tmp_path):
    make_day_dir(tmp_path, days_ago(999))
    prune_session_directories(tmp_path / "sessions", max_days=0, max_gigabytes=0)
    assert (tmp_path / "sessions" / days_ago(999)).exists()


def test_a_missing_root_is_a_no_op(tmp_path):
    result = prune_session_directories(tmp_path / "does_not_exist", max_days=7, max_gigabytes=1)
    assert result == {"removed_days": 0, "freed_bytes": 0}


# ---- flat, date-prefixed files ---------------------------------------------

def test_old_flat_files_are_removed_by_day_limit(tmp_path):
    make_flat_file(tmp_path, days_ago(30))
    make_flat_file(tmp_path, TODAY)
    result = prune_flat_recordings(tmp_path / "recordings", max_days=7, max_gigabytes=0)
    assert result["removed_files"] == 1
    remaining = list((tmp_path / "recordings").iterdir())
    assert len(remaining) == 1 and TODAY in remaining[0].name


def test_flat_files_from_today_survive_the_size_cap(tmp_path):
    make_flat_file(tmp_path, days_ago(2), size=500_000, name_suffix="old")
    make_flat_file(tmp_path, TODAY, size=500_000, name_suffix="new")
    prune_flat_recordings(tmp_path / "recordings", max_days=0, max_gigabytes=0.0001)
    remaining = [p.name for p in (tmp_path / "recordings").iterdir()]
    assert len(remaining) == 1 and TODAY in remaining[0]


def test_files_without_a_recognisable_date_prefix_are_left_alone(tmp_path):
    directory = tmp_path / "recordings"
    directory.mkdir(parents=True)
    (directory / "not_dated.mp4").write_bytes(b"0" * 1024)
    prune_flat_recordings(directory, max_days=1, max_gigabytes=0)
    assert (directory / "not_dated.mp4").exists()
