"""Pull quality-gated customer/staff crops out of a recorded video, for the
browser labeller (``scripts/run_labeler.py``) to sort into customer/staff/bad_crop.

Reuses exactly the detector + tracker + quality gate the live pipeline uses to
decide a crop is even worth classifying (``RoleTracker.assess`` /
``should_classify``) -- so what lands here is the same population the live
classifier would have scored, not an arbitrary sample of frames. No
classification happens; the point is fresh, real crops for a human to label,
not a prediction.

Filenames follow the convention ``training/data.py`` already parses for the
leak-free train/val split (``sample_group``): one video is one group, so
crops from the same recording can never end up split across train and test.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timedelta
from pathlib import Path

import cv2

from ..config import AppConfig
from ..geometry import clip_box
from ..models import PersonDetector, build_tracker, parse_tracks
from ..pipeline.roles import RoleTracker
from ..pipeline.source import VideoFileSource

LOGGER = logging.getLogger(__name__)


def _video_hash(video: Path) -> str:
    return hashlib.sha1(str(video.resolve()).encode()).hexdigest()[:8]


def harvest_crops(config: AppConfig, video: Path, output: Path, camera: str,
                  session_start: datetime | None = None, max_seconds: float = 0.0) -> dict:
    video = Path(video)
    session_start = session_start or datetime.fromtimestamp(video.stat().st_mtime)
    session_tag = f"{session_start:%Y-%m-%d_%H-%M-%S}"
    vhash = _video_hash(video)

    source = VideoFileSource(video)
    max_frames = int(max_seconds * source.fps) if max_seconds > 0 else None
    detector = PersonDetector(config.detector, config.model_path(config.detector.weights))
    tracker = build_tracker(config.tracker, config.model_path(config.tracker.reid_weights),
                            source.fps)
    roles = RoleTracker(config.classifier)

    original_dir = output / camera / "original"
    masked_dir = output / camera / "masked"
    original_dir.mkdir(parents=True, exist_ok=True)
    masked_dir.mkdir(parents=True, exist_ok=True)

    saved = frame_index = 0
    try:
        while True:
            if max_frames is not None and frame_index >= max_frames:
                break
            ok, frame = source.read()
            if not ok or frame is None:
                break

            detections = detector.detect(frame, (0, 0))
            tracks = parse_tracks(tracker.update(detections.as_boxmot(), frame), len(detections))
            bounds = (frame.shape[1], frame.shape[0])

            # RoleTracker's cadence gate compares against wall-clock time by
            # default (time.monotonic()), which is wrong here: offline
            # processing runs many times faster than the video plays, so real
            # elapsed time barely advances between frames and the gate would
            # throttle almost everything after the first sample. Passing the
            # simulated video timeline instead reproduces the live pipeline's
            # actual sampling cadence (classifier.max_hz per second of footage).
            video_now = frame_index / source.fps
            for track in tracks:
                if not roles.should_classify(track.track_id, now=video_now):
                    continue
                box = clip_box(detections.boxes[track.detection_index],
                               frame.shape[1], frame.shape[0])
                crop = frame[box[1]:box[3], box[0]:box[2]]
                mask_crop = detections.mask_in_frame(track.detection_index, box)
                quality = roles.assess(crop, mask_crop, box, bounds)
                if not quality.ok:
                    roles.reject(track.track_id)
                    continue
                # A sample gets classified in the live pipeline too, so the
                # cadence (classifier.max_hz) matches; here it just gates how
                # often the SAME person is saved, not how often they're scored.
                roles.observe(track.track_id, 0.0, now=video_now)

                elapsed = timedelta(seconds=frame_index / source.fps)
                moment = session_start + elapsed
                base = (f"{camera}_{session_tag}__vhash_{vhash}"
                       f"__t_{moment:%H-%M-%S}-{moment.microsecond // 1000:03d}"
                       f"__f_{frame_index:09d}"
                       f"__bbox_{box[0]:04d}-{box[1]:04d}-{box[2]:04d}-{box[3]:04d}"
                       f"__det_{track.track_id:03d}")
                cv2.imwrite(str(original_dir / f"{base}.jpg"), crop,
                           [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(str(masked_dir / f"{base}.png"), mask_crop,
                           [cv2.IMWRITE_PNG_COMPRESSION, 6])
                saved += 1
            frame_index += 1
            if frame_index % 500 == 0:
                LOGGER.info("%s: %d frames, %d crops saved", video.name, frame_index, saved)
    finally:
        source.release()

    LOGGER.info("%s -> %d crops in %s/%s", video.name, saved, camera, session_tag)
    return {"video": str(video), "camera": camera, "session": session_tag,
            "frames": frame_index, "crops_saved": saved}


def harvest_directory(config: AppConfig, sessions_dir: Path, output: Path, camera: str,
                      pattern: str = "*", max_seconds: float = 0.0) -> list[dict]:
    """Harvest crops from every recording under ``sessions_dir`` (recursively)."""
    videos = sorted(p for p in Path(sessions_dir).rglob(pattern)
                    if p.suffix.lower() in (".mp4", ".avi", ".mkv"))
    if not videos:
        LOGGER.warning("no recordings found under %s", sessions_dir)
        return []
    return [harvest_crops(config, video, output, camera, max_seconds=max_seconds)
           for video in videos]
