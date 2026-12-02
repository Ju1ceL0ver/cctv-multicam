"""How many people are inside the shop right now.

Two counts are maintained, because they fail in opposite directions:

* **net** -- entries minus exits. Exact as long as every crossing is detected,
  and completely indifferent to whether the tracker held anyone's identity.
  This is the primary number, because counting people in and out is the core
  requirement and it must not depend on re-identification working.
* **tracked** -- the set of track ids currently believed to be inside. Richer
  (it can name who), but it *undercounts* the moment identity churns, and an
  exit from a track we never saw enter cannot decrement it at all.

Occupancy gates recording, so it fails safe: when the two disagree the larger
wins, and a person we are unsure about stays counted rather than cutting a
visit recording short.

A person is inside from the moment their track produces an ``entry`` until
either an ``exit`` fires for that track, or their track has not been observed
anywhere for a timeout.  Two timeouts are used: a short one for tracks last
seen next to the door (they most likely walked out and were simply lost during
the crossing) and a long one for tracks last seen deep in the shop (they are
out of the door camera's view, which is normal and must not clear the count).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from ..types import OccupancySnapshot, Role


@dataclass
class Presence:
    track_id: int
    role: Role
    entered_at: float
    last_seen_at: float
    last_distance: float = 0.0
    near_door: bool = False


class OccupancyTracker:
    def __init__(self, config, door_proximity_px: float = 220.0):
        self.config = config
        self.door_proximity_px = door_proximity_px
        self.inside: dict[int, Presence] = {}
        self.peak = 0
        # Net counting, independent of identity.
        self.entries = 0
        self.exits = 0
        self.staff_entries = 0
        self.staff_exits = 0

    # ---- track lifecycle -------------------------------------------------
    def on_entry(self, track_id: int, role: Role, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        if role == "staff" and not self.config.count_passersby:
            pass  # staff are tracked too; the recorder decides what to do with them
        if role == "staff":
            self.staff_entries += 1
        else:
            self.entries += 1
        presence = self.inside.get(track_id)
        if presence is None:
            self.inside[track_id] = Presence(track_id, role, now, now)
        else:
            presence.role, presence.last_seen_at = role, now
        self.peak = max(self.peak, self.customer_count())

    def on_exit(self, track_id: int, role: Role = "customer") -> None:
        # Counted whether or not this track was ever seen entering: the exit
        # happened, and refusing to count it would make the net drift upward.
        if role == "staff":
            self.staff_exits += 1
        else:
            self.exits += 1
        self.inside.pop(track_id, None)

    def on_observation(self, track_id: int, role: Role, distance: float,
                       now: float | None = None) -> None:
        presence = self.inside.get(track_id)
        if presence is None:
            return
        now = time.monotonic() if now is None else now
        presence.last_seen_at = now
        presence.role = role
        presence.last_distance = distance
        presence.near_door = abs(distance) <= self.door_proximity_px

    def on_role_change(self, track_id: int, role: Role) -> None:
        presence = self.inside.get(track_id)
        if presence is not None:
            presence.role = role

    def merge(self, source_id: int, target_id: int) -> None:
        source = self.inside.pop(source_id, None)
        if source is None:
            return
        target = self.inside.get(target_id)
        if target is None:
            source.track_id = target_id
            self.inside[target_id] = source
        else:
            target.last_seen_at = max(target.last_seen_at, source.last_seen_at)
            target.entered_at = min(target.entered_at, source.entered_at)

    # ---- expiry ---------------------------------------------------------
    def expire(self, now: float | None = None) -> list[int]:
        now = time.monotonic() if now is None else now
        long_timeout = self.config.presence_timeout_seconds
        short_timeout = self.config.near_door_timeout_seconds
        dropped = []
        for track_id, presence in list(self.inside.items()):
            timeout = short_timeout if presence.near_door else long_timeout
            if now - presence.last_seen_at > timeout:
                del self.inside[track_id]
                dropped.append(track_id)
        return dropped

    # ---- queries --------------------------------------------------------
    def net_customers(self) -> int:
        """Entries minus exits, floored at zero."""
        return max(0, self.entries - self.exits)

    def net_staff(self) -> int:
        return max(0, self.staff_entries - self.staff_exits)

    def customer_ids(self) -> list[int]:
        return sorted(tid for tid, p in self.inside.items() if p.role != "staff")

    def staff_ids(self) -> list[int]:
        return sorted(tid for tid, p in self.inside.items() if p.role == "staff")

    def customer_count(self) -> int:
        """The number used for recording and reporting: the net count.

        Net is authoritative because counting people in and out is the core
        requirement and it does not depend on re-identification. The tracked
        set is not used here: it *undercounts* when identity churns and
        *overcounts* when ids linger after their owner has left, and taking the
        larger of the two would let those ghosts keep the shop looking busy.
        """
        return self.net_customers()

    def tracked_customer_count(self) -> int:
        return len(self.customer_ids())

    def staff_count(self) -> int:
        return self.net_staff()

    def snapshot(self, session_id: str = "", recording: bool = False) -> OccupancySnapshot:
        return OccupancySnapshot(
            inside_customers=self.customer_count(),
            inside_staff=self.staff_count(),
            customer_ids=self.customer_ids(),
            staff_ids=self.staff_ids(),
            session_id=session_id,
            recording=recording,
        )

    def reset(self) -> None:
        """Clear tracked identities. Net counts survive: a camera reconnect
        does not mean everyone left the shop."""
        self.inside.clear()
