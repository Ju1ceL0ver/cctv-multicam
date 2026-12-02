"""Records that flow between the pipeline stages and out to the sinks."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

Role = Literal["staff", "customer", "passerby", "unknown"]
EventKind = Literal["entry", "exit"]

EVENT_FIELDS = [
    "event_id", "site_id", "camera", "camera_ip", "time_local", "time_utc",
    "unix_ms", "track_id", "global_id", "event", "role", "role_locked",
    "staff_probability", "detection_confidence", "classifier_samples",
    "foot_x", "foot_y", "box_x1", "box_y1", "box_x2", "box_y2",
    "frame_index", "unmatched", "session_id", "snapshot_full", "snapshot_crop",
]

SESSION_FIELDS = [
    "session_id", "site_id", "camera", "started_local", "ended_local",
    "duration_seconds", "customers", "peak_occupancy", "entry_events",
    "exit_events", "video_path", "frames_written", "closed_reason",
]

TRACK_FIELDS = [
    "time_local", "site_id", "camera", "track_id", "global_id", "role",
    "role_locked", "staff_probability", "samples", "entered", "inside",
    "first_seen_frame", "last_seen_frame",
]


def local_now() -> datetime:
    return datetime.now().astimezone()


@dataclass
class CrossingEvent:
    """One person crossing the door line, in one direction."""

    track_id: int
    event: EventKind
    role: Role
    staff_probability: float
    detection_confidence: float
    box: tuple[int, int, int, int]
    foot: tuple[int, int]
    frame_index: int
    classifier_samples: int = 0
    role_locked: bool = False
    global_id: int | None = None
    unmatched: bool = False
    session_id: str = ""
    snapshot_full: str = ""
    snapshot_crop: str = ""
    site_id: str = ""
    camera: str = ""
    camera_ip: str = ""
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    moment: datetime = field(default_factory=local_now)

    def to_row(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "site_id": self.site_id,
            "camera": self.camera,
            "camera_ip": self.camera_ip,
            "time_local": self.moment.isoformat(timespec="milliseconds"),
            "time_utc": self.moment.astimezone(timezone.utc).isoformat(timespec="milliseconds"),
            "unix_ms": int(self.moment.timestamp() * 1000),
            "track_id": self.track_id,
            "global_id": self.global_id if self.global_id is not None else self.track_id,
            "event": self.event,
            "role": self.role,
            "role_locked": self.role_locked,
            "staff_probability": round(self.staff_probability, 4),
            "detection_confidence": round(self.detection_confidence, 4),
            "classifier_samples": self.classifier_samples,
            "foot_x": self.foot[0], "foot_y": self.foot[1],
            "box_x1": self.box[0], "box_y1": self.box[1],
            "box_x2": self.box[2], "box_y2": self.box[3],
            "frame_index": self.frame_index,
            "unmatched": self.unmatched,
            "session_id": self.session_id,
            "snapshot_full": self.snapshot_full,
            "snapshot_crop": self.snapshot_crop,
        }


@dataclass
class VisitSession:
    """A stretch of wall-clock time during which customers were in the shop."""

    session_id: str
    started_at: datetime
    site_id: str = ""
    camera: str = ""
    ended_at: datetime | None = None
    customers: set[int] = field(default_factory=set)
    peak_occupancy: int = 0
    entry_events: int = 0
    exit_events: int = 0
    video_path: str = ""
    frames_written: int = 0
    closed_reason: str = ""

    def to_row(self) -> dict[str, Any]:
        duration = ((self.ended_at or local_now()) - self.started_at).total_seconds()
        return {
            "session_id": self.session_id,
            "site_id": self.site_id,
            "camera": self.camera,
            "started_local": self.started_at.isoformat(timespec="milliseconds"),
            "ended_local": self.ended_at.isoformat(timespec="milliseconds") if self.ended_at else "",
            "duration_seconds": round(duration, 1),
            "customers": len(self.customers),
            "peak_occupancy": self.peak_occupancy,
            "entry_events": self.entry_events,
            "exit_events": self.exit_events,
            "video_path": self.video_path,
            "frames_written": self.frames_written,
            "closed_reason": self.closed_reason,
        }


@dataclass
class OccupancySnapshot:
    inside_customers: int
    inside_staff: int
    customer_ids: list[int]
    staff_ids: list[int]
    session_id: str = ""
    recording: bool = False
    moment: datetime = field(default_factory=local_now)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["moment"] = self.moment.isoformat(timespec="milliseconds")
        return payload
