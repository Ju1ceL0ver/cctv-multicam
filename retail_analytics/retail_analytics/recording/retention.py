"""Cap disk used by video recordings, oldest first.

Recording is the one thing in this pipeline whose cost scales with GB, not KB
-- everything else (events, cards, snapshots) is small. This is the backstop:
whatever the retention settings are, the recordings folder stays under them,
the same way ``sinks/outbox.py`` already bounds the CRM outbox.

Two on-disk shapes are pruned by the same rule (oldest day first, never touch
today):

* ``sessions/<YYYYMMDD>/*``           -- occupancy-gated per-visit recordings
* ``recordings/<YYYYMMDD_HHMMSS>_*``  -- continuous segmented recordings (flat files)
"""

from __future__ import annotations

import logging
import re
import shutil
from datetime import datetime, timedelta
from pathlib import Path

LOGGER = logging.getLogger(__name__)

_DATE_PREFIX = re.compile(r"^(\d{8})")


def _human(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit in ("B", "KB") else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def _dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def prune_session_directories(root: Path, max_days: int, max_gigabytes: float) -> dict:
    """``root`` holds dated subdirectories, e.g. ``sessions/20260829/``."""
    if not root.is_dir():
        return {"removed_days": 0, "freed_bytes": 0}
    today = datetime.now().strftime("%Y%m%d")
    days = sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdigit())

    removed, freed = [], 0
    if max_days > 0:
        cutoff = (datetime.now() - timedelta(days=max_days)).strftime("%Y%m%d")
        for day in list(days):
            if day.name < cutoff and day.name != today:
                freed += _dir_size(day)
                shutil.rmtree(day, ignore_errors=True)
                removed.append(day.name)
                days.remove(day)

    if max_gigabytes > 0:
        limit = max_gigabytes * 1024 ** 3
        # Today is never pruned by the size cap either: a busy day's footage
        # must survive until the next day's harvest run has a chance at it.
        prunable = [d for d in days if d.name != today]
        while prunable and sum(_dir_size(d) for d in days) > limit:
            victim = prunable.pop(0)
            freed += _dir_size(victim)
            shutil.rmtree(victim, ignore_errors=True)
            removed.append(victim.name)
            days.remove(victim)

    if removed:
        LOGGER.info("pruned %d day(s) of sessions (%s freed): %s",
                   len(removed), _human(freed), ", ".join(removed))
    return {"removed_days": len(removed), "freed_bytes": freed}


def prune_flat_recordings(root: Path, max_days: int, max_gigabytes: float) -> dict:
    """``root`` holds flat files named ``YYYYMMDD_HHMMSS_...``, e.g. ``recordings/``."""
    if not root.is_dir():
        return {"removed_files": 0, "freed_bytes": 0}
    today = datetime.now().strftime("%Y%m%d")
    files = []
    for path in root.iterdir():
        if not path.is_file():
            continue
        match = _DATE_PREFIX.match(path.name)
        if match:
            files.append((match.group(1), path))
    files.sort()

    removed, freed = [], 0
    if max_days > 0:
        cutoff = (datetime.now() - timedelta(days=max_days)).strftime("%Y%m%d")
        for date, path in list(files):
            if date < cutoff and date != today:
                freed += path.stat().st_size
                path.unlink(missing_ok=True)
                removed.append(path.name)
                files.remove((date, path))

    if max_gigabytes > 0:
        limit = max_gigabytes * 1024 ** 3
        prunable = [(d, p) for d, p in files if d != today]
        while prunable and sum(p.stat().st_size for _, p in files) > limit:
            date, path = prunable.pop(0)
            freed += path.stat().st_size
            path.unlink(missing_ok=True)
            removed.append(path.name)
            files.remove((date, path))

    if removed:
        LOGGER.info("pruned %d recording(s) (%s freed)", len(removed), _human(freed))
    return {"removed_files": len(removed), "freed_bytes": freed}


def prune_recordings(output_dir: Path, config) -> dict:
    """Enforce ``config.retention_max_days`` / ``config.retention_max_gigabytes``
    over both recording shapes under ``output_dir``."""
    if config.retention_max_days <= 0 and config.retention_max_gigabytes <= 0:
        return {}
    sessions = prune_session_directories(output_dir / "sessions", config.retention_max_days,
                                         config.retention_max_gigabytes)
    flat = prune_flat_recordings(output_dir / "recordings", config.retention_max_days,
                                 config.retention_max_gigabytes)
    return {"sessions": sessions, "recordings": flat}
