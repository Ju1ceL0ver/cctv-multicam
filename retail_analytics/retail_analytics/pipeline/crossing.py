"""Line-crossing state machine.

The original implementation fired an event whenever the sign of one raw bbox
foot point flipped between two consecutive frames.  That is why the old
``entrance_events.csv`` is dominated by ``exit / passerby`` rows: a noise
detection spawns a fresh track ID somewhere on the shop side of the line, the
box jitters, the sign flips, and an "exit" is logged for a person who was never
there.

**Crossing detection does not depend on stable identity.** That is deliberate:
the tracker is good at holding a person for the second or two of a doorway
crossing and much worse at holding them for a whole visit. Counting people in
and out is the core requirement, and it must not fail because re-identification
did. So when a track vanishes and a new id appears in the same place moments
later, the new one *inherits* the crossing state of the old one (see
``_adopt``). Without that handover an id switch in the middle of a crossing
loses the event outright: the new state starts with no committed side and zero
age, so both the side-change test and the minimum-age test silently reject it.

Identity is a layer on top, not a precondition. ``entered``/``exited`` are
recorded for diagnostics and for pairing entries with exits where identity did
hold, but an exit is emitted whether or not we ever saw that person enter.

This version requires *all* of the following before it emits an event:

1. the track is old enough to be real (``min_track_age_frames``);
2. the smoothed foot point has been strictly beyond the band on side X for
   ``confirm_frames`` samples, and previously was strictly beyond it on side -X;
3. the perpendicular travel between the furthest point reached on the old side
   and the current position is at least ``min_travel_px`` -- a bounding box that
   twitches just past the band on both sides cannot trigger it;
4. the per-track cooldown has expired.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..geometry import DoorGeometry


@dataclass
class CrossingState:
    smoothed_foot: np.ndarray | None = None
    committed_side: int = 0            # last side we fully believe in
    # The FURTHEST the track got from the line while on that side.  Using the
    # most recent same-side distance instead lets the reference creep toward the
    # line as the person approaches it, which silently disables the travel gate.
    committed_extreme: float = 0.0
    pending_side: int = 0
    pending_count: int = 0
    first_frame: int = -1
    last_frame: int = -1
    last_event_at: float = -1e9
    entered: bool = False
    exited: bool = False
    entry_count: int = 0
    exit_count: int = 0
    history: list[float] = field(default_factory=list)

    @property
    def age_frames(self) -> int:
        return max(0, self.last_frame - self.first_frame)


@dataclass
class _Orphan:
    """A track that just vanished, kept briefly so a successor can inherit it."""

    position: np.ndarray
    committed_side: int
    committed_extreme: float
    first_frame: int
    last_frame: int
    entered: bool
    exited: bool
    last_event_at: float


@dataclass
class CrossingDecision:
    event: str | None = None           # "entry" | "exit" | None
    unmatched: bool = False
    distance: float = 0.0
    side: int = 0


class CrossingDetector:
    def __init__(self, geometry: DoorGeometry, config):
        self.geometry = geometry
        self.config = config
        self.states: dict[int, CrossingState] = {}
        self._orphans: dict[int, _Orphan] = {}
        self.handovers = 0
        # Authored in reference pixels like every other distance in the config.
        self._handover_distance = (config.handover_max_distance_px
                                   * float(sum(geometry.scale) / 2))

    def state(self, track_id: int) -> CrossingState:
        return self.states.setdefault(track_id, CrossingState())

    def _adopt(self, foot: np.ndarray, frame_index: int) -> CrossingState | None:
        """Inherit the crossing state of a track that just vanished nearby.

        This is what makes counting survive an id switch. It is looser than the
        appearance-based stitcher on purpose: to continue counting we only need
        to believe this is the same *body* still moving through the doorway, not
        to know who it is.
        """
        if not self.config.handover_enabled:
            return None
        best_id, best_distance = None, float("inf")
        for track_id, orphan in self._orphans.items():
            if frame_index - orphan.last_frame > self.config.handover_max_gap_frames:
                continue
            distance = float(np.linalg.norm(foot - orphan.position))
            if distance <= self._handover_distance and distance < best_distance:
                best_id, best_distance = track_id, distance
        if best_id is None:
            return None
        orphan = self._orphans.pop(best_id)
        self.handovers += 1
        return CrossingState(
            smoothed_foot=orphan.position.copy(),
            committed_side=orphan.committed_side,
            committed_extreme=orphan.committed_extreme,
            first_frame=orphan.first_frame,
            last_frame=orphan.last_frame,
            entered=orphan.entered,
            exited=orphan.exited,
            last_event_at=orphan.last_event_at,
        )

    def begin_frame(self, live_ids, frame_index: int) -> None:
        """Retire states whose track is absent from this frame.

        Called before the per-track updates, so a track id that is *born* in
        this frame can inherit the state of one that died in it. A
        retire-after-N-frames rule cannot do this: the successor appears
        immediately, not N frames later, and by the time the predecessor was
        retired the successor had already started from nothing.
        """
        live = set(live_ids)
        for track_id, state in list(self.states.items()):
            if track_id in live:
                continue
            if state.smoothed_foot is not None:
                self._orphans[track_id] = _Orphan(
                    position=state.smoothed_foot.copy(),
                    committed_side=state.committed_side,
                    committed_extreme=state.committed_extreme,
                    first_frame=state.first_frame, last_frame=state.last_frame,
                    entered=state.entered, exited=state.exited,
                    last_event_at=state.last_event_at)
            del self.states[track_id]
        cutoff = frame_index - self.config.handover_max_gap_frames
        for track_id in [t for t, o in self._orphans.items() if o.last_frame < cutoff]:
            del self._orphans[track_id]

    def _smooth(self, state: CrossingState, foot: np.ndarray) -> np.ndarray:
        alpha = float(self.config.foot_smoothing)
        if state.smoothed_foot is None:
            state.smoothed_foot = foot.astype(np.float32).copy()
        else:
            state.smoothed_foot = (alpha * foot + (1.0 - alpha) * state.smoothed_foot).astype(np.float32)
        return state.smoothed_foot

    def update(self, track_id: int, foot: np.ndarray, frame_index: int,
               now: float | None = None) -> CrossingDecision:
        now = time.monotonic() if now is None else now
        state = self.states.get(track_id)
        if state is None:
            # A brand-new id at the doorway is far more often the same person
            # under a new number than a new person; inherit if we can.
            state = self._adopt(np.asarray(foot, dtype=np.float32), frame_index) \
                or CrossingState()
            self.states[track_id] = state
        if state.first_frame < 0:
            state.first_frame = frame_index
        state.last_frame = frame_index

        point = self._smooth(state, np.asarray(foot, dtype=np.float32))
        distance = self.geometry.signed_distance(point)
        state.history.append(distance)
        if len(state.history) > 64:
            del state.history[:-64]

        side = self.geometry.side(point)
        decision = CrossingDecision(distance=distance, side=side or state.committed_side)

        if side == 0:                       # inside the hysteresis band: nothing commits
            state.pending_side, state.pending_count = 0, 0
            return decision

        if side == state.pending_side:
            state.pending_count += 1
        else:
            state.pending_side, state.pending_count = side, 1

        if state.pending_count < self.config.confirm_frames:
            return decision

        # The side is now confirmed.
        previous_side = state.committed_side
        previous_extreme = state.committed_extreme
        state.pending_side, state.pending_count = 0, 0

        if previous_side == side:
            # Same side again: only extend how far out we have been.
            if abs(distance) > abs(state.committed_extreme):
                state.committed_extreme = distance
            return decision

        state.committed_side = side
        state.committed_extreme = distance
        if previous_side == 0:
            return decision                 # first commit; nothing was crossed
        if state.age_frames < self.config.min_track_age_frames:
            return decision                 # too young to be trusted
        if abs(distance - previous_extreme) < self.geometry.min_travel:
            return decision                 # a twitching box, not a walk-through
        if now - state.last_event_at < self.config.cooldown_seconds:
            return decision

        state.last_event_at = now
        if side == 1:
            state.entered, state.entry_count = True, state.entry_count + 1
            decision.event = "entry"
        else:
            state.exited, state.exit_count = True, state.exit_count + 1
            decision.event = "exit"
            decision.unmatched = bool(self.config.flag_unmatched_exits) and not state.entered
        return decision

    def forget(self, track_id: int) -> None:
        self.states.pop(track_id, None)
        self._orphans.pop(track_id, None)

    def prune(self, frame_index: int) -> list[int]:
        ttl = self.config.track_ttl_frames
        stale = [tid for tid, st in self.states.items() if frame_index - st.last_frame > ttl]
        for track_id in stale:
            del self.states[track_id]
        return stale

    def merge(self, source_id: int, target_id: int) -> None:
        """Fold a stitched-away track's crossing history into its parent."""
        source = self.states.pop(source_id, None)
        if source is None:
            return
        target = self.states.setdefault(target_id, CrossingState())
        target.entered = target.entered or source.entered
        target.exited = target.exited or source.exited
        target.entry_count += source.entry_count
        target.exit_count += source.exit_count
        target.last_event_at = max(target.last_event_at, source.last_event_at)
        if target.first_frame < 0:
            target.first_frame = source.first_frame
