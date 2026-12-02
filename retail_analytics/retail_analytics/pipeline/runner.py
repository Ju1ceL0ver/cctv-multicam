"""The realtime loop.

Per frame:

    capture -> detect (door ROI) -> track (frame coords) -> stitch global ids
            -> quality-gate + classify roles -> crossing state machine
            -> occupancy -> recording / snapshots / sinks -> annotate

Everything that can block (video encoding, JPEG encoding, HTTP) runs on its own
thread, so the only work on this thread is GPU inference and bookkeeping.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from zoneinfo import ZoneInfo

from ..geometry import (build_geometry, clip_box, foot_point, with_full_frame_roi,
                        with_travel)
from ..models import (PersonDetector, RoleClassifier, TrackStitcher, build_tracker,
                      parse_tracks, track_embeddings)
from ..recording import OccupancyRecorder, SegmentedWriter
from ..recording.retention import prune_recordings
from ..schedule import Window
from ..snapshots import SnapshotSaver, draw_label
from ..types import CrossingEvent, local_now
from .crossing import CrossingDetector
from .occupancy import OccupancyTracker
from .roles import RoleTracker, role_color
from .source import FrameSource

LOGGER = logging.getLogger(__name__)


class RealtimeRunner:
    def __init__(self, config, source: FrameSource, sinks, output_dir: Path | None = None):
        self.config = config
        self.source = source
        self.sinks = sinks
        self.output_dir = output_dir or config.output_root
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.detector = PersonDetector(config.detector, config.model_path(config.detector.weights))
        self.classifier = RoleClassifier(config.classifier,
                                         config.model_path(config.classifier.weights))

        self.geometry = with_travel(
            build_geometry(config.door, source.width, source.height),
            config.crossing.min_travel_px)
        if config.detector.full_frame:
            self.geometry = with_full_frame_roi(self.geometry, source.width, source.height)
        roi = self.geometry.roi
        LOGGER.info("detector ROI x=%d:%d y=%d:%d (%dx%d of %dx%d)%s",
                    roi[0], roi[2], roi[1], roi[3], roi[2] - roi[0], roi[3] - roi[1],
                    source.width, source.height,
                    "  (full frame)" if config.detector.full_frame else "")

        self.tracker = build_tracker(config.tracker,
                                     config.model_path(config.tracker.reid_weights),
                                     source.fps)
        self.stitcher = TrackStitcher(config.tracker)
        self.crossing = CrossingDetector(self.geometry, config.crossing)
        self.roles = RoleTracker(config.classifier, self.geometry.roi_size)
        self.occupancy = OccupancyTracker(config.occupancy,
                                          door_proximity_px=self.geometry.side_threshold * 12)

        self.recorder = None
        self.continuous = {}
        self._setup_recording()

        self.snapshots = (SnapshotSaver(config.snapshots, self.output_dir)
                          if config.snapshots.mode != "off" else None)

        self.frame_index = 0
        self.started_at = 0.0
        self.inference_seconds = 0.0
        self.events_emitted = 0
        self._last_summary = 0.0
        self._last_occupancy = 0.0
        self._occupancy_signature: tuple | None = None
        self._last_heartbeat = 0.0
        self._last_event_at: str = ""
        self._scramble_offset = 0
        self._last_frame_at = 0.0
        self._last_retention = 0.0

    # ---- setup ----------------------------------------------------------
    def _setup_recording(self) -> None:
        mode = self.config.recording.mode
        record = self.config.recording
        if mode in ("occupancy", "both"):
            self.recorder = OccupancyRecorder(
                record, self.output_dir, self.source.fps,
                site_id=self.config.api.site_id, camera=self.config.camera.name,
                on_session_closed=self.sinks.on_session)
        if mode in ("continuous", "both"):
            width = record.width or self.source.width
            height = int(round(self.source.height * width / self.source.width)) // 2 * 2
            self.continuous["raw"] = SegmentedWriter(
                self.output_dir, "raw", width, height, record.fps or self.source.fps,
                record.codec, record.quality, record.segment_minutes, record.queue_frames)

    def warmup(self) -> None:
        x1, y1, x2, y2 = self.geometry.roi
        self.detector.warmup(y2 - y1, x2 - x1)
        self.classifier.warmup()
        LOGGER.info("models warmed up")

    def _global_id(self, track_id: int) -> int:
        """Stable id for a track, or a deliberately unstable one under test.

        With runtime.id_scramble_frames set, every track is handed a brand-new
        identity every N frames. That is far worse than any real tracker, and
        the in/out count is expected to survive it: crossing state is handed
        over between ids by proximity, and occupancy is net entries minus exits.
        """
        base = self.stitcher.global_id(track_id)
        every = self.config.runtime.id_scramble_frames
        if every <= 0:
            return base
        return base + 1_000_000 * (1 + self.frame_index // every)

    # ---- per-frame stages -----------------------------------------------
    def _classify_tracks(self, frame: np.ndarray, detections, tracks) -> None:
        """Quality-gate crops, then classify the survivors in one batch."""
        originals, focused, pending = [], [], []
        roi = self.geometry.roi
        bounds = (roi[2] - roi[0], roi[3] - roi[1])
        now = time.monotonic()

        for track in tracks:
            global_id = self._global_id(track.track_id)
            if not self.roles.should_classify(global_id, now):
                continue
            box = clip_box(detections.boxes[track.detection_index],
                           frame.shape[1], frame.shape[0])
            crop = frame[box[1]:box[3], box[0]:box[2]]
            mask_crop = detections.mask_in_frame(track.detection_index, box)
            roi_box = (box[0] - roi[0], box[1] - roi[1], box[2] - roi[0], box[3] - roi[1])
            quality = self.roles.assess(crop, mask_crop, roi_box, bounds)
            if not quality.ok:
                self.roles.reject(global_id)
                continue
            original_tensor, focused_tensor = self.classifier.prepare(crop, mask_crop)
            originals.append(original_tensor)
            focused.append(focused_tensor)
            pending.append(global_id)

        if pending:
            for global_id, logit in zip(pending, self.classifier.classify(originals, focused)):
                self.roles.observe(global_id, float(logit), now)

    def _handle_crossings(self, frame: np.ndarray, detections, tracks) -> list[CrossingEvent]:
        events: list[CrossingEvent] = []
        # Retire absent tracks first, so an id born this frame can inherit the
        # crossing state of one that died this frame.
        self.crossing.begin_frame(
            {self._global_id(track.track_id) for track in tracks},
            self.frame_index)
        for track in tracks:
            global_id = self._global_id(track.track_id)
            box = clip_box(detections.boxes[track.detection_index],
                           frame.shape[1], frame.shape[0])
            foot = foot_point(box)
            decision = self.crossing.update(global_id, foot, self.frame_index)
            role = self.roles.role(global_id)
            self.occupancy.on_observation(global_id, role, decision.distance)

            if decision.event is None:
                continue
            if decision.event == "entry":
                self.roles.mark_entered(global_id)
                role = self.roles.role(global_id)
                self.occupancy.on_entry(global_id, role)
            else:
                self.occupancy.on_exit(global_id, role)

            state = self.roles.state(global_id)
            smoothed = self.crossing.state(global_id).smoothed_foot
            events.append(CrossingEvent(
                track_id=track.track_id, global_id=global_id, event=decision.event,
                role=role, staff_probability=state.staff_probability,
                detection_confidence=float(detections.scores[track.detection_index]),
                box=box, foot=(int(smoothed[0]), int(smoothed[1])),
                frame_index=self.frame_index, classifier_samples=state.samples,
                role_locked=state.locked, unmatched=decision.unmatched,
                site_id=self.config.api.site_id, camera=self.config.camera.name,
                camera_ip=self.config.camera.ip,
            ))
            LOGGER.info("%s: global=%d track=%d role=%s p_staff=%.2f%s",
                        decision.event, global_id, track.track_id, role,
                        state.staff_probability, " (unmatched)" if decision.unmatched else "")
        return events

    def _annotate(self, frame: np.ndarray, detections, tracks) -> np.ndarray:
        output = frame.copy()
        rx1, ry1, rx2, ry2 = self.geometry.roi
        cv2.line(output, tuple(self.geometry.a.astype(int)), tuple(self.geometry.b.astype(int)),
                 (0, 230, 255), 3, cv2.LINE_AA)
        cv2.circle(output, tuple(self.geometry.inside.astype(int)), 7, (0, 230, 255), -1)
        cv2.rectangle(output, (rx1, ry1), (rx2, ry2), (80, 80, 80), 1)

        for track in tracks:
            global_id = self._global_id(track.track_id)
            box = clip_box(detections.boxes[track.detection_index],
                           frame.shape[1], frame.shape[0])
            role = self.roles.role(global_id)
            color = role_color(role)
            mask = detections.masks[track.detection_index].astype(bool)
            region = output[ry1:ry2, rx1:rx2]
            overlay = region.copy()
            overlay[mask] = color
            output[ry1:ry2, rx1:rx2] = cv2.addWeighted(overlay, 0.20, region, 0.80, 0)
            cv2.rectangle(output, box[:2], box[2:], color, 2)
            state = self.roles.state(global_id)
            draw_label(output, f"{role.upper()} #{global_id} S:{state.staff_probability:.2f}",
                       box[0], box[1] - 4, color)

        inside = self.occupancy.customer_count()
        banner = (f"customers inside: {inside} | staff: {self.occupancy.staff_count()}"
                  f" | recording: {'yes' if self.recorder and self.recorder.recording else 'no'}"
                  f" | {datetime.now():%H:%M:%S}")
        draw_label(output, banner, 18, 40, (0, 120, 220), scale=0.7)
        return output

    def _write_preview(self, frame: np.ndarray) -> None:
        """Never let a cosmetic preview end a multi-hour run.

        On Windows the atomic replace is denied while a viewer, Explorer
        thumbnail or antivirus holds the destination open.
        """
        temporary = self.output_dir / ".preview.tmp.jpg"
        target = self.output_dir / "preview_latest.jpg"
        try:
            if not cv2.imwrite(str(temporary), frame,
                               [cv2.IMWRITE_JPEG_QUALITY, self.config.output.preview_quality]):
                return
            for _ in range(3):
                try:
                    os.replace(temporary, target)
                    return
                except PermissionError:
                    time.sleep(0.05)
        except Exception as error:
            LOGGER.debug("preview skipped: %s", error)

    def _minimum_visible_seconds(self) -> float:
        """How long a person must stay visible for a crossing to be counted.

        The gates are in FRAMES, so the wall-clock window they imply shrinks and
        grows with the achieved AI framerate. Three confirming samples on the
        old side, three on the new, and the minimum track age on top.
        """
        fps = self.frame_index / max(1e-6, self.inference_seconds)
        frames = max(2 * self.config.crossing.confirm_frames,
                     self.config.crossing.min_track_age_frames)
        return frames / max(0.1, fps)

    def _write_heartbeat(self, status: str = "running") -> None:
        """Liveness for the service watchdog: small, atomic, never fatal."""
        path = self.output_dir / self.config.output.heartbeat_file
        elapsed = max(1e-6, time.monotonic() - self.started_at)
        payload = {
            "status": status,
            "pid": os.getpid(),
            "updated_at": local_now().isoformat(timespec="seconds"),
            "uptime_seconds": round(elapsed),
            "frames": self.frame_index,
            "fps": round(self.frame_index / elapsed, 2),
            "ai_fps": round(self.frame_index / max(1e-6, self.inference_seconds), 2),
            "events": self.events_emitted,
            "last_event_at": self._last_event_at,
            "customers_inside": self.occupancy.customer_count(),
            "staff_inside": self.occupancy.staff_count(),
            "recording": bool(self.recorder and self.recorder.recording),
            "camera_reconnects": getattr(self.source, "reconnects", 0),
            "frames_dropped": getattr(self.source, "dropped", 0),
            "tracks": len(self.roles.states),
            "stitches": self.stitcher.merges,
            "handovers": self.crossing.handovers,
            # A person walking briskly through a door is visible for roughly a
            # second; if this approaches that, crossings start being missed.
            "min_visible_seconds": round(self._minimum_visible_seconds(), 2),
        }
        temporary = path.with_suffix(".tmp")
        try:
            temporary.write_text(json.dumps(payload, indent=1), encoding="utf-8")
            os.replace(temporary, path)
        except Exception as error:
            LOGGER.debug("heartbeat skipped: %s", error)

    def _write_summary(self) -> None:
        rows = []
        moment = local_now().isoformat(timespec="milliseconds")
        for global_id, state in self.roles.states.items():
            crossing = self.crossing.states.get(global_id)
            rows.append({
                "time_local": moment, "site_id": self.config.api.site_id,
                "camera": self.config.camera.name, "track_id": global_id,
                "global_id": global_id, "role": self.roles.role(global_id),
                "role_locked": state.locked,
                "staff_probability": round(state.staff_probability, 4),
                "samples": state.samples, "entered": state.entered,
                "inside": global_id in self.occupancy.inside,
                "first_seen_frame": crossing.first_frame if crossing else -1,
                "last_seen_frame": crossing.last_frame if crossing else -1,
            })
        for sink in getattr(self.sinks, "sinks", []):
            if hasattr(sink, "write_tracks"):
                sink.write_tracks(rows)

    def _build_operating_window(self) -> tuple[Window | None, ZoneInfo | None]:
        config = self.config.runtime
        if not config.operating_hours_enabled:
            return None, None
        return Window(config.operating_start_hour, config.operating_end_hour), \
            ZoneInfo(self.config.camera.timezone)

    def _operating_hours_ended(self, operating_window: Window | None,
                               operating_tz: ZoneInfo | None) -> bool:
        """True the instant the configured window closes.

        Checked every frame, not on a slower cadence: the whole point of
        operating hours is releasing the GPU the moment the window closes, not
        drifting minutes past it under load.
        """
        if operating_window is None:
            return False
        return not operating_window.contains(local_now().astimezone(operating_tz))

    # ---- main loop ------------------------------------------------------
    def run(self) -> None:
        config = self.config
        self.warmup()
        self.started_at = time.monotonic()
        self._write_heartbeat("starting")
        min_interval = 1.0 / config.runtime.max_fps if config.runtime.max_fps > 0 else 0.0
        rx1, ry1, rx2, ry2 = self.geometry.roi
        operating_window, operating_tz = self._build_operating_window()

        try:
            while True:
                if (config.runtime.duration_seconds > 0
                        and time.monotonic() - self.started_at >= config.runtime.duration_seconds):
                    LOGGER.info("duration of %.0fs reached", config.runtime.duration_seconds)
                    break
                if self._operating_hours_ended(operating_window, operating_tz):
                    LOGGER.info("operating hours (%02d:00-%02d:00) ended; stopping to free the GPU",
                                config.runtime.operating_start_hour, config.runtime.operating_end_hour)
                    break
                ok, frame = self.source.read()
                if not ok or frame is None:
                    LOGGER.info("source exhausted")
                    break
                if min_interval and time.monotonic() - self._last_frame_at < min_interval:
                    continue
                self._last_frame_at = time.monotonic()

                if "raw" in self.continuous:
                    self.continuous["raw"].submit(frame)

                started = time.perf_counter()
                detections = self.detector.detect(frame[ry1:ry2, rx1:rx2], (rx1, ry1))
                # The tracker sees frame coordinates and the FULL frame, so its
                # ReID crops and its motion model agree with our geometry.
                raw_tracks = self.tracker.update(detections.as_boxmot(), frame)
                tracks = parse_tracks(raw_tracks, len(detections))

                for source_id, target_id in self.stitcher.update(
                        tracks, track_embeddings(self.tracker)):
                    merged_from = self.stitcher.global_of.get(source_id, source_id)
                    merged_to = self.stitcher.global_id(target_id)
                    if merged_from != merged_to:
                        self.roles.merge(merged_from, merged_to)
                        self.crossing.merge(merged_from, merged_to)
                        self.occupancy.merge(merged_from, merged_to)

                self._classify_tracks(frame, detections, tracks)
                annotated = self._annotate(frame, detections, tracks)
                events = self._handle_crossings(frame, detections, tracks)
                self.inference_seconds += time.perf_counter() - started

                self.occupancy.expire()
                if self.recorder is not None:
                    self.recorder.update(
                        annotated if config.recording.annotate else frame,
                        self.occupancy.customer_count(), self.occupancy.staff_count())
                # Both of these must happen AFTER the update: the entry that
                # opens a session would otherwise be attributed to no session.
                session_id = self.recorder.session_id if self.recorder else ""
                for event in events:
                    if self.recorder is not None:
                        self.recorder.note_event(event.event, event.global_id, event.role)

                for event in events:
                    event.session_id = session_id
                    if self.snapshots is not None:
                        event.snapshot_full, event.snapshot_crop = self.snapshots.submit(
                            annotated, frame, event)
                    self.sinks.on_event(event)
                    self.events_emitted += 1
                    self._last_event_at = event.moment.isoformat(timespec="seconds")

                self._tick(annotated)
                self.frame_index += 1
                if config.runtime.display:
                    cv2.imshow("retail analytics - q to quit", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        except KeyboardInterrupt:
            LOGGER.info("stopped by user")
        finally:
            self.close()

    def _tick(self, annotated: np.ndarray) -> None:
        config = self.config
        now = time.monotonic()
        if config.output.preview_fps > 0:
            every = max(1, int(round(self.source.fps / config.output.preview_fps)))
            if self.frame_index % every == 0:
                self._write_preview(annotated)
        # Emit on change, plus a slow heartbeat.  The old 5-second metronome
        # wrote ~7000 identical lines a day to occupancy.jsonl.
        snapshot = self.occupancy.snapshot(
            self.recorder.session_id if self.recorder else "",
            bool(self.recorder and self.recorder.recording))
        signature = (tuple(snapshot.customer_ids), tuple(snapshot.staff_ids),
                     snapshot.recording, snapshot.session_id)
        if signature != self._occupancy_signature or now - self._last_occupancy >= 300.0:
            self.sinks.on_occupancy(snapshot)
            self._occupancy_signature = signature
            self._last_occupancy = now
        if now - self._last_summary >= config.output.summary_interval_seconds:
            self._write_summary()
            self._last_summary = now
        if now - self._last_heartbeat >= config.output.heartbeat_seconds:
            self._write_heartbeat()
            self._last_heartbeat = now
        for global_id in self.crossing.prune(self.frame_index):
            self.roles.forget(global_id)
        if now - self._last_retention >= config.recording.retention_check_seconds:
            try:
                prune_recordings(self.output_dir, config.recording)
            except Exception as error:  # disk bookkeeping must never end a run
                LOGGER.error("retention check failed: %s", error)
            self._last_retention = now
        if self.frame_index and self.frame_index % config.runtime.stats_every_frames == 0:
            fps = self.frame_index / max(1e-6, self.inference_seconds)
            LOGGER.info("frames=%d ai=%.1f fps events=%d inside=%d tracks=%d "
                        "stitched=%d handovers=%d",
                        self.frame_index, fps, self.events_emitted,
                        self.occupancy.customer_count(), len(self.roles.states),
                        self.stitcher.merges, self.crossing.handovers)
            window = self._minimum_visible_seconds()
            if window > 1.0:
                # The crossing gates are counted in frames, so a slow pipeline
                # widens them in wall-clock terms until a brisk walker can pass
                # without ever being sampled enough times on each side.
                LOGGER.warning(
                    "AI is at %.1f fps: a person must now stay visible %.1f s to be "
                    "counted. Lower detector.imgsz, or reduce crossing.confirm_frames "
                    "/ min_track_age_frames.", fps, window)

    def close(self) -> None:
        self.source.release()
        if self.recorder is not None:
            self.recorder.close()
        for writer in self.continuous.values():
            writer.close()
        if self.snapshots is not None:
            self.snapshots.close()
        self._write_summary()
        self._write_heartbeat("stopped")
        self.sinks.close()
        if self.config.runtime.display:
            cv2.destroyAllWindows()
        elapsed = time.monotonic() - self.started_at
        LOGGER.info("done: %d frames in %.0fs (%.1f fps), %d events, %d stitches",
                    self.frame_index, elapsed,
                    self.frame_index / max(1e-6, elapsed), self.events_emitted,
                    self.stitcher.merges)
