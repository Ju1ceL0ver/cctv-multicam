"""Offline segmentation pass over a recorded video.

This is the good offline pipeline from the old ``inference.py``, kept intact in
substance (YOLO-seg -> BoT-SORT+ReID -> dual-view role classifier -> mask
overlay) but reusing the same modules as the live runner, so the two can no
longer drift apart.

Two entry points:

* ``segment_video``  -- one file in, one annotated file (+ per-track JSON) out.
* ``segment_sessions`` -- run over every visit recording produced by the live
  pipeline.  This is the "record while customers are inside, analyse later"
  half of the workflow: the live pass stays cheap at the door, and the heavy
  full-frame segmentation runs afterwards on just the interesting minutes.
"""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from pathlib import Path

import cv2

from ..config import AppConfig
from ..geometry import clip_box
from ..models import PersonDetector, RoleClassifier, build_tracker, parse_tracks
from ..pipeline.roles import RoleTracker, role_color
from ..pipeline.source import VideoFileSource
from ..recording.writer import extension_for, open_writer
from ..snapshots import draw_label

LOGGER = logging.getLogger(__name__)


def segment_video(config: AppConfig, video: Path, output_dir: Path,
                  full_frame: bool = True, max_seconds: float = 0.0,
                  write_video: bool = True) -> dict:
    """Segment, track and classify every person in one recording."""
    video, output_dir = Path(video), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source = VideoFileSource(video)
    max_frames = int(max_seconds * source.fps) if max_seconds > 0 else None

    detector = PersonDetector(config.detector, config.model_path(config.detector.weights))
    classifier = RoleClassifier(config.classifier, config.model_path(config.classifier.weights))
    tracker = build_tracker(config.tracker, config.model_path(config.tracker.reid_weights),
                            source.fps)
    roles = RoleTracker(config.classifier)

    if full_frame:
        roi = (0, 0, source.width, source.height)
    else:
        from ..geometry import build_geometry
        roi = build_geometry(config.door, source.width, source.height).roi
    rx1, ry1, rx2, ry2 = roi

    writer = None
    if write_video:
        target = output_dir / f"{video.stem}_segmented.{extension_for(config.recording.codec)}"
        writer = open_writer(target, source.width, source.height, source.fps,
                             config.recording.codec, config.recording.quality)

    tracks_seen: dict[int, dict] = {}
    timeline: list[dict] = defaultdict(list)
    frame_index = 0
    started = time.monotonic()

    try:
        while True:
            if max_frames is not None and frame_index >= max_frames:
                break
            ok, frame = source.read()
            if not ok or frame is None:
                break

            detections = detector.detect(frame[ry1:ry2, rx1:rx2], (rx1, ry1))
            tracks = parse_tracks(tracker.update(detections.as_boxmot(), frame), len(detections))

            originals, focused, pending = [], [], []
            bounds = (rx2 - rx1, ry2 - ry1)
            for track in tracks:
                box = clip_box(detections.boxes[track.detection_index],
                               frame.shape[1], frame.shape[0])
                crop = frame[box[1]:box[3], box[0]:box[2]]
                mask_crop = detections.mask_in_frame(track.detection_index, box)
                roi_box = (box[0] - rx1, box[1] - ry1, box[2] - rx1, box[3] - ry1)
                if not roles.should_classify(track.track_id):
                    continue
                if not roles.assess(crop, mask_crop, roi_box, bounds).ok:
                    roles.reject(track.track_id)
                    continue
                original_tensor, focused_tensor = classifier.prepare(crop, mask_crop)
                originals.append(original_tensor)
                focused.append(focused_tensor)
                pending.append(track.track_id)
            if pending:
                for track_id, logit in zip(pending, classifier.classify(originals, focused)):
                    roles.observe(track_id, float(logit))

            output = frame.copy() if writer is not None else None
            for track in tracks:
                box = clip_box(detections.boxes[track.detection_index],
                               frame.shape[1], frame.shape[0])
                role = roles.role(track.track_id)
                state = roles.state(track.track_id)
                record = tracks_seen.setdefault(track.track_id, {
                    "track_id": track.track_id, "first_frame": frame_index,
                    "first_seen_seconds": round(frame_index / source.fps, 2),
                })
                record.update({
                    "last_frame": frame_index,
                    "last_seen_seconds": round(frame_index / source.fps, 2),
                    "role": role, "staff_probability": round(state.staff_probability, 4),
                    "samples": state.samples,
                })
                timeline[track.track_id].append({
                    "frame": frame_index, "box": list(box),
                    "score": round(float(detections.scores[track.detection_index]), 4),
                })
                if output is not None:
                    color = role_color(role)
                    mask = detections.masks[track.detection_index].astype(bool)
                    region = output[ry1:ry2, rx1:rx2]
                    overlay = region.copy()
                    overlay[mask] = color
                    output[ry1:ry2, rx1:rx2] = cv2.addWeighted(overlay, 0.28, region, 0.72, 0)
                    contours, _ = cv2.findContours(
                        detections.masks[track.detection_index], cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(output[ry1:ry2, rx1:rx2], contours, -1, color, 2)
                    draw_label(output, f"{role.upper()} #{track.track_id} "
                                       f"S:{state.staff_probability:.2f}",
                               box[0], box[1] - 4, color)

            if writer is not None and output is not None:
                writer.write(output)
            frame_index += 1
            if frame_index % 200 == 0:
                LOGGER.info("%s: %d frames (%.1f fps), %d tracks", video.name, frame_index,
                            frame_index / max(1e-6, time.monotonic() - started), len(tracks_seen))
    finally:
        source.release()
        if writer is not None:
            writer.release()

    staff = sum(1 for r in tracks_seen.values() if r["role"] == "staff")
    summary = {
        "video": str(video),
        "frames": frame_index,
        "fps": source.fps,
        "duration_seconds": round(frame_index / max(1.0, source.fps), 1),
        "tracks": len(tracks_seen),
        "staff_tracks": staff,
        "customer_tracks": len(tracks_seen) - staff,
        "processing_seconds": round(time.monotonic() - started, 1),
        "people": sorted(tracks_seen.values(), key=lambda r: r["first_frame"]),
    }
    (output_dir / f"{video.stem}_tracks.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / f"{video.stem}_timeline.json").write_text(
        json.dumps(timeline, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("%s -> %d tracks (%d staff) in %.0fs", video.name, len(tracks_seen), staff,
                summary["processing_seconds"])
    return summary


def segment_sessions(config: AppConfig, sessions_dir: Path | None = None,
                     output_dir: Path | None = None, pattern: str = "*",
                     skip_existing: bool = True, **kwargs) -> list[dict]:
    """Batch-process every visit recording the live pipeline produced."""
    sessions_dir = Path(sessions_dir or (config.output_root / "sessions"))
    output_dir = Path(output_dir or (config.output_root / "offline"))
    videos = sorted(p for p in sessions_dir.rglob(pattern)
                    if p.suffix.lower() in (".avi", ".mp4", ".mkv"))
    if not videos:
        LOGGER.warning("no session recordings under %s", sessions_dir)
        return []
    summaries = []
    for video in videos:
        target = output_dir / f"{video.stem}_tracks.json"
        if skip_existing and target.exists():
            LOGGER.info("skip %s (already processed)", video.name)
            continue
        try:
            summaries.append(segment_video(config, video, output_dir, **kwargs))
        except Exception as error:
            LOGGER.error("offline pass failed on %s: %s", video.name, error)
    return summaries
