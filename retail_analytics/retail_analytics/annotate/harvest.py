"""Pull candidate frames for annotation, with the current detector's own
suggestions attached.

The suggestions are what make this fast to use: the human's job becomes
*correcting* boxes -- move an edge, delete a false positive, draw the one the
detector missed -- rather than drawing every person from a blank frame. That
is a large multiple in review speed, and it also means the training set
automatically emphasises what the current model gets wrong: a frame it is
confident and correct about needs almost no editing and is confirmed in a
keystroke, while a frame it garbles is exactly the one worth a person's time.

Layout produced under ``--output``::

    <output>/
    ├── images/<group>/000123.jpg
    └── suggestions/<group>/000123.json      # the detector's own boxes; read-only

``<group>`` is one video (or one camera + calendar day for a live capture) --
the unit that must not be split across train/val later, because consecutive
frames from one clip look nearly identical.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ..config import AppConfig
from ..models.detector import PersonDetector
from ..pipeline.source import VideoFileSource
from .boxes import Box, suppress_duplicates


def effective_harvest_confidence(pipeline_confidence: float, requested: float) -> float:
    """The YOLO-level conf= to actually harvest with: the requested value,
    verbatim -- never the live pipeline's own ``config.detector.confidence``.

    Named and tested on its own because the bug it fixes is easy to reintroduce
    silently: build the harvest detector from the SAME shared ``config.detector``
    the live pipeline uses, and its 0.25 default filters low-confidence boxes
    out inside ``predict()`` before this module ever sees them -- the harvest
    ``confidence=0.10`` argument would then do nothing, and the suggestions
    would come back suspiciously sparse with no error to explain why.
    ``pipeline_confidence`` is accepted (not just ignored) so the call site
    reads as "compare against the pipeline's own value", which is the check
    a future change here should preserve.
    """
    return requested

LOGGER = logging.getLogger(__name__)


def blur_score(image: np.ndarray) -> float:
    """Variance of the Laplacian -- low means motion-blurred or out of focus."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def harvest_video(config: AppConfig, video: Path, output: Path, group: str,
                  every_n_frames: int = 25, confidence: float = 0.10,
                  min_blur: float = 8.0, max_frames: int = 0,
                  jpeg_quality: int = 95) -> dict:
    """Sample frames from one video and attach detector suggestions to each.

    A LOW confidence threshold on purpose (default 0.10, well below the live
    pipeline's 0.25): a box the model is unsure about is exactly the kind of
    example worth a human's judgement. High-confidence boxes still dominate the
    suggestions; the low ones just aren't hidden.

    This threshold has to reach YOLO's own ``conf=`` argument, not just filter
    what comes back afterwards -- the live pipeline's ``config.detector.confidence``
    (0.25) is applied *inside* ``predict()``, so anything below it is discarded
    before this function ever sees it. A copy of the detector config is used
    with confidence lowered to the harvest value for exactly that reason.
    """
    import dataclasses
    source = VideoFileSource(video)
    harvest_confidence = effective_harvest_confidence(config.detector.confidence, confidence)
    harvest_detector_config = dataclasses.replace(config.detector, confidence=harvest_confidence)
    detector = PersonDetector(harvest_detector_config, config.model_path(config.detector.weights))
    detector.warmup(source.height, source.width)

    image_dir, suggestion_dir = output / "images" / group, output / "suggestions" / group
    image_dir.mkdir(parents=True, exist_ok=True)
    suggestion_dir.mkdir(parents=True, exist_ok=True)

    saved = skipped_blur = frame_index = 0
    try:
        while True:
            if max_frames and saved >= max_frames:
                break
            ok, frame = source.read()
            if not ok or frame is None:
                break
            if frame_index % every_n_frames != 0:
                frame_index += 1
                continue

            sharpness = blur_score(frame)
            if sharpness < min_blur:
                skipped_blur += 1
                frame_index += 1
                continue

            detections = detector.detect(frame, (0, 0))
            keep = detections.scores >= confidence
            boxes = [Box(*(float(v) for v in box), confidence=float(score), source="model")
                    for box, score in zip(detections.boxes[keep], detections.scores[keep])]
            boxes = suppress_duplicates(boxes)

            stem = f"{frame_index:07d}"
            cv2.imwrite(str(image_dir / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            (suggestion_dir / f"{stem}.json").write_text(
                json.dumps({"width": frame.shape[1], "height": frame.shape[0],
                           "sharpness": round(sharpness, 1),
                           "boxes": [asdict(b) for b in boxes]}, indent=1),
                encoding="utf-8")
            saved += 1
            frame_index += 1
            if saved % 100 == 0:
                LOGGER.info("%s: %d frames harvested (%d skipped as blurred)",
                           group, saved, skipped_blur)
    finally:
        source.release()

    LOGGER.info("%s -> %d frames (%d skipped as too blurred to be worth labelling)",
               video.name, saved, skipped_blur)
    return {"video": str(video), "group": group, "frames_saved": saved,
            "frames_skipped_blur": skipped_blur}


def harvest_from_snapshots(source_dir: Path, output: Path, group: str,
                           limit: int = 0) -> dict:
    """Reuse crops already sitting in a dataset collector's output.

    No detector run here -- ``dataset/rtsp_collector.py`` already ran one and
    kept only crops that passed its own quality gate, so these are full
    snapshots worth a second look with no suggestions attached (the human
    draws boxes from scratch on these -- useful for cameras that never got a
    detector pass, or for double-checking the collector's own gate).
    """
    image_dir = output / "images" / group
    suggestion_dir = output / "suggestions" / group
    image_dir.mkdir(parents=True, exist_ok=True)
    suggestion_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for path in sorted(source_dir.glob("*.jpg")):
        if limit and saved >= limit:
            break
        image = cv2.imread(str(path))
        if image is None:
            continue
        stem = f"{saved:07d}"
        cv2.imwrite(str(image_dir / f"{stem}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (suggestion_dir / f"{stem}.json").write_text(
            json.dumps({"width": image.shape[1], "height": image.shape[0],
                       "sharpness": None, "boxes": []}, indent=1), encoding="utf-8")
        saved += 1
    return {"source": str(source_dir), "group": group, "frames_saved": saved}


def default_group(video: Path) -> str:
    return f"{video.stem}_{datetime.now():%Y%m%d}"
