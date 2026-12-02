"""Periodic snapshot collector -- the training-data half of the system.

Ported from ``cam1.py``.  Behaviour is the same (connect to each camera, grab a
frame every N seconds during opening hours, segment people, write the snapshot +
per-person original/masked crops + metadata), with four fixes:

* credentials come from the environment, not from a literal in the source;
* the reader thread keeps only the newest frame, so a slow disk cannot make the
  collector save minutes-old frames;
* crops that are useless for training (tiny, border-clipped, blurred) are
  rejected at capture time instead of polluting the labelling queue;
* the crop filename records the camera and capture session, which is what
  ``training/data.py`` needs to build a leak-free split.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from ultralytics import YOLO

from ..devices import yolo_device

LOGGER = logging.getLogger(__name__)

SNAPSHOT_FIELDS = ["snapshot_id", "camera_id", "source_ip", "frame_time_local",
                   "unix_time_ms", "snapshot_sha256", "snapshot_path", "frame_width",
                   "frame_height", "model", "device", "inference_ms", "detections_count",
                   "kept_count"]
DETECTION_FIELDS = ["sample_id", "snapshot_id", "camera_id", "frame_time_local",
                    "detection_index", "confidence", "bbox_x1", "bbox_y1", "bbox_x2",
                    "bbox_y2", "mask_area_px", "mask_bbox_coverage", "sharpness",
                    "original_crop_path", "masked_crop_path", "rejected_reason"]


@dataclass
class CollectorConfig:
    output_dir: str = "data/rtsp_dataset"
    start_hour: int = 10
    end_hour: int = 18
    interval_seconds: float = 10.0
    max_frame_age_seconds: float = 5.0
    confidence: float = 0.30
    iou: float = 0.70
    imgsz: int = 1024
    jpeg_quality: int = 95
    png_compression: int = 9
    min_box_height: int = 110
    min_box_width: int = 44
    min_sharpness: float = 14.0
    min_mask_fill: float = 0.15
    border_margin: int = 6
    crop_padding: int = 6


class _Reader(threading.Thread):
    """Always-newest-frame RTSP reader."""

    def __init__(self, name: str, url: str, timezone: ZoneInfo, stop: threading.Event):
        super().__init__(name=f"reader-{name}", daemon=True)
        self.camera, self.url, self.tz, self.stop = name, url, timezone, stop
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._stamp: datetime | None = None

    def run(self) -> None:
        while not self.stop.is_set():
            capture = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not capture.isOpened():
                LOGGER.warning("[%s] cannot connect", self.camera)
                capture.release()
                self.stop.wait(2)
                continue
            LOGGER.info("[%s] connected", self.camera)
            while not self.stop.is_set():
                ok, frame = capture.read()
                if not ok or frame is None:
                    LOGGER.warning("[%s] stream lost", self.camera)
                    break
                with self._lock:
                    self._frame, self._stamp = frame, datetime.now(self.tz)
            capture.release()
            with self._lock:
                self._frame, self._stamp = None, None
            if not self.stop.is_set():
                self.stop.wait(2)

    def latest(self, max_age: float):
        with self._lock:
            if self._frame is None or self._stamp is None:
                return None, None
            frame, stamp = self._frame.copy(), self._stamp
        if (datetime.now(self.tz) - stamp).total_seconds() > max_age:
            return None, None
        return frame, stamp


def _append_csv(path: Path, fields: list[str], row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or not path.stat().st_size
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def _next_capture_time(now: datetime, config: CollectorConfig) -> datetime:
    """Align captures to the interval grid, inside opening hours only."""
    interval = max(1.0, config.interval_seconds)
    target = now + timedelta(seconds=interval - (now.timestamp() % interval))
    if target.hour < config.start_hour:
        return target.replace(hour=config.start_hour, minute=0, second=0, microsecond=0)
    if target.hour >= config.end_hour:
        return (target + timedelta(days=1)).replace(
            hour=config.start_hour, minute=0, second=0, microsecond=0)
    return target


def collect(app_config, config: CollectorConfig, cameras: dict[str, str],
            duration_seconds: float = 0.0) -> None:
    """cameras: {name: rtsp_url}."""
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    tz = ZoneInfo(app_config.camera.timezone)
    root = app_config.resolve(config.output_dir)
    model_path = app_config.model_path(app_config.detector.weights)
    model = YOLO(str(model_path), task="segment")
    LOGGER.info("collector: %s -> %s (%02d:00-%02d:00 %s, every %.0fs)",
                ", ".join(cameras), root, config.start_hour, config.end_hour,
                app_config.camera.timezone, config.interval_seconds)

    stop = threading.Event()
    readers = {name: _Reader(name, url, tz, stop) for name, url in cameras.items()}
    for reader in readers.values():
        reader.start()

    started = time.monotonic()
    try:
        while not stop.is_set():
            if duration_seconds > 0 and time.monotonic() - started >= duration_seconds:
                break
            now = datetime.now(tz)
            target = _next_capture_time(now, config)
            wait = (target - datetime.now(tz)).total_seconds()
            if wait > 0 and stop.wait(min(wait, 5.0)):
                break
            if (target - datetime.now(tz)).total_seconds() > 0:
                continue
            for name, reader in readers.items():
                frame, stamp = reader.latest(config.max_frame_age_seconds)
                if frame is None:
                    LOGGER.warning("[%s] no fresh frame", name)
                    continue
                try:
                    _process(model, config, root, name, frame, stamp, str(model_path.name))
                except Exception as error:
                    LOGGER.error("[%s] processing failed: %s", name, error)
    except KeyboardInterrupt:
        LOGGER.info("stopped by user")
    finally:
        stop.set()
        for reader in readers.values():
            reader.join(timeout=5)


def _process(model, config: CollectorConfig, root: Path, camera: str,
             frame: np.ndarray, stamp: datetime, model_name: str) -> None:
    height, width = frame.shape[:2]
    stamp_text = stamp.strftime("%Y-%m-%dT%H-%M-%S-") + f"{stamp.microsecond // 1000:03d}"
    stamp_text += stamp.strftime("%z")

    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, config.jpeg_quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    payload = buffer.tobytes()
    digest = hashlib.sha256(payload).hexdigest()
    snapshot_id = f"{camera}__ts_{stamp_text}__sha256_{digest[:12]}"

    camera_root = root / camera
    snapshot_path = camera_root / "snapshots" / f"{snapshot_id}.jpg"
    _atomic_write(snapshot_path, payload)

    started = time.perf_counter()
    result = model.predict(source=frame, classes=[0], imgsz=config.imgsz,
                           conf=config.confidence, iou=config.iou, retina_masks=True,
                           device=yolo_device(), verbose=False)[0]
    inference_ms = (time.perf_counter() - started) * 1000

    boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else np.empty((0, 4))
    scores = result.boxes.conf.cpu().numpy() if result.boxes is not None else np.empty((0,))
    masks = result.masks.data.cpu().numpy() if result.masks is not None else None

    kept = 0
    for index in range(len(boxes)):
        x1, y1, x2, y2 = (int(v) for v in boxes[index])
        x1, y1 = max(0, x1 - config.crop_padding), max(0, y1 - config.crop_padding)
        x2, y2 = min(width, x2 + config.crop_padding), min(height, y2 + config.crop_padding)
        box_width, box_height = x2 - x1, y2 - y1
        base = f"{snapshot_id}__bbox_{x1:04d}-{y1:04d}-{x2:04d}-{y2:04d}__det_{index:02d}"
        row = {"sample_id": base, "snapshot_id": snapshot_id, "camera_id": camera,
               "frame_time_local": stamp.isoformat(timespec="milliseconds"),
               "detection_index": index, "confidence": round(float(scores[index]), 4),
               "bbox_x1": x1, "bbox_y1": y1, "bbox_x2": x2, "bbox_y2": y2}

        reason = ""
        if box_height < config.min_box_height or box_width < config.min_box_width:
            reason = "too_small"
        elif (x1 <= config.border_margin or y1 <= config.border_margin
              or x2 >= width - config.border_margin or y2 >= height - config.border_margin):
            reason = "clipped"

        mask_crop = None
        if not reason and masks is not None and index < len(masks):
            mask = masks[index]
            if mask.shape != (height, width):
                mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            mask_crop = ((mask > 0.5).astype(np.uint8) * 255)[y1:y2, x1:x2]
            fill = float(np.count_nonzero(mask_crop)) / max(1, box_width * box_height)
            row["mask_area_px"] = int(np.count_nonzero(mask_crop))
            row["mask_bbox_coverage"] = round(fill, 4)
            if fill < config.min_mask_fill:
                reason = "mask_too_thin"

        crop = frame[y1:y2, x1:x2]
        if not reason and crop.size:
            sharpness = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY),
                                            cv2.CV_64F).var())
            row["sharpness"] = round(sharpness, 2)
            if sharpness < config.min_sharpness:
                reason = "blurred"

        if reason or mask_crop is None or not crop.size:
            row["rejected_reason"] = reason or "no_mask"
            _append_csv(camera_root / "detections_metadata.csv", DETECTION_FIELDS, row)
            continue

        original_path = camera_root / "original" / f"{base}.jpg"
        masked_path = camera_root / "masked" / f"{base}.png"
        ok_crop, crop_buffer = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 100])
        ok_mask, mask_buffer = cv2.imencode(
            ".png", mask_crop, [cv2.IMWRITE_PNG_COMPRESSION, config.png_compression])
        if not (ok_crop and ok_mask):
            continue
        _atomic_write(original_path, crop_buffer.tobytes())
        _atomic_write(masked_path, mask_buffer.tobytes())
        row.update(original_crop_path=str(original_path), masked_crop_path=str(masked_path),
                   rejected_reason="")
        _append_csv(camera_root / "detections_metadata.csv", DETECTION_FIELDS, row)
        kept += 1

    _append_csv(camera_root / "snapshots_metadata.csv", SNAPSHOT_FIELDS, {
        "snapshot_id": snapshot_id, "camera_id": camera,
        "frame_time_local": stamp.isoformat(timespec="milliseconds"),
        "unix_time_ms": int(stamp.timestamp() * 1000), "snapshot_sha256": digest,
        "snapshot_path": str(snapshot_path), "frame_width": width, "frame_height": height,
        "model": model_name, "device": str(yolo_device()),
        "inference_ms": round(inference_ms, 1), "detections_count": len(boxes),
        "kept_count": kept,
    })
    (camera_root / "metadata").mkdir(parents=True, exist_ok=True)
    (camera_root / "metadata" / f"{snapshot_id}.json").write_text(
        json.dumps({"snapshot_id": snapshot_id, "detections": len(boxes), "kept": kept},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    LOGGER.info("[%s] %s: %d detections, %d kept (%.0f ms)",
                camera, stamp.strftime("%H:%M:%S"), len(boxes), kept, inference_ms)
