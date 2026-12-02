"""Operating-hours gate.

A window is a half-open [start_hour, end_hour) in local time. `start == end`
means "always on" -- there is no way to express a zero-length window otherwise,
and an accidental `10, 10` in a config file is far more likely to mean "I
didn't set this" than "never run".

Wrapping past midnight is supported (e.g. 22 -> 6 for an overnight shop) even
though the feature was asked for as a same-day window (10 -> 21), because the
one-line difference costs nothing and the alternative is a subtly wrong
`start < end` assumption baked in for anyone who reaches for this later.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta


@dataclass(frozen=True)
class Window:
    start_hour: int
    end_hour: int

    @property
    def always_on(self) -> bool:
        return self.start_hour == self.end_hour

    def contains(self, moment: datetime) -> bool:
        if self.always_on:
            return True
        hour = moment.hour + moment.minute / 60 + moment.second / 3600
        if self.start_hour < self.end_hour:
            return self.start_hour <= hour < self.end_hour
        return hour >= self.start_hour or hour < self.end_hour     # wraps past midnight

    def next_start(self, moment: datetime) -> datetime:
        """The next moment the window opens, strictly after `moment`."""
        candidate = moment.replace(hour=self.start_hour, minute=0, second=0, microsecond=0)
        if candidate <= moment:
            candidate += timedelta(days=1)
        return candidate

    def next_end(self, moment: datetime) -> datetime:
        """The next moment the window closes, assuming `moment` is inside it."""
        candidate = moment.replace(hour=self.end_hour, minute=0, second=0, microsecond=0)
        if candidate <= moment:
            candidate += timedelta(days=1)
        return candidate

    def seconds_until_open(self, moment: datetime) -> float:
        if self.contains(moment):
            return 0.0
        return (self.next_start(moment) - moment).total_seconds()

    def seconds_until_close(self, moment: datetime) -> float:
        if not self.contains(moment):
            return 0.0
        return (self.next_end(moment) - moment).total_seconds()


def write_waiting_heartbeat(path, next_start, config) -> None:
    """A lightweight heartbeat for the "outside operating hours" state.

    No models are loaded here and no GPU memory is held -- this only proves the
    supervising process itself is alive and knows when it will start, so a
    status check overnight reads as "waiting as designed", not "stale / hung".
    """
    import json
    import os

    from .types import local_now

    payload = {
        "status": "waiting_for_hours",
        "pid": os.getpid(),
        "updated_at": local_now().isoformat(timespec="seconds"),
        "next_start_at": next_start.isoformat(timespec="seconds"),
        "operating_hours": f"{config.operating_start_hour:02d}:00-{config.operating_end_hour:02d}:00",
    }
    temporary = path.with_suffix(".tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        os.replace(temporary, path)
    except Exception:
        pass    # cosmetic; must never break the wait loop


def parse_hours(text: str) -> tuple[int, int]:
    """Parse a "10-21" style CLI argument into (start_hour, end_hour)."""
    try:
        start_text, end_text = text.split("-", 1)
        start, end = int(start_text), int(end_text)
    except ValueError as error:
        raise ValueError(f"expected HH-HH (e.g. 10-21), got {text!r}") from error
    if not (0 <= start <= 24 and 0 <= end <= 24):
        raise ValueError(f"hours must be 0..24, got {text!r}")
    return start % 24, end % 24
