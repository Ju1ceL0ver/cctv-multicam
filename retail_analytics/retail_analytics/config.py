"""Typed configuration for the whole pipeline.

Everything that used to live as a module-level constant in ``retail_realtime.py``
/ ``inference.py`` / ``cam1.py`` is expressed here, loaded from a YAML file and
overridable from the environment.  Camera credentials never appear in the YAML:
they are read from ``RA_CAM_<NAME>_PASSWORD`` (see ``.env.example``).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

try:
    import yaml
except ImportError:  # keeps the package importable without PyYAML
    yaml = None

LOGGER = logging.getLogger(__name__)

CODE_ROOT = Path(__file__).resolve().parents[1]
# Where the camera's data lives (runs/, the CRM outbox, an old .env): CCTV_RETAIL from the settings file, else here.
REPO_ROOT = Path(os.environ.get("CCTV_RETAIL") or CODE_ROOT)
DEFAULT_CONFIG_PATH = (REPO_ROOT / "configs" / "default.yaml"
                       if (REPO_ROOT / "configs" / "default.yaml").exists() else CODE_ROOT / "configs" / "default.yaml")

# The door line and the inside point are authored against this frame size and
# rescaled to whatever the camera actually delivers.
REFERENCE_SIZE = (1920, 1080)


@dataclass
class CameraConfig:
    name: str = "cam1"
    ip: str = "192.168.99.241"
    port: int = 554
    user: str = "admin"
    password: str = ""          # filled from the environment, never from YAML
    channel: int = 1
    subtype: int = 0
    url_template: str = (
        "rtsp://{user}:{password}@{ip}:{port}/cam/realmonitor"
        "?channel={channel}&subtype={subtype}"
    )
    rtsp_transport: str = "tcp"
    timezone: str = "Asia/Ho_Chi_Minh"

    def rtsp_url(self) -> str:
        if not self.password:
            raise RuntimeError(
                f"No password for camera {self.name!r}. Set "
                f"RA_CAM_{self.name.upper()}_PASSWORD (see .env.example)."
            )
        return self.url_template.format(
            user=quote(self.user, safe=""),
            password=quote(self.password, safe=""),
            ip=self.ip, port=self.port, channel=self.channel, subtype=self.subtype,
        )

    def redacted_url(self) -> str:
        return self.url_template.format(
            user=quote(self.user, safe=""), password="***",
            ip=self.ip, port=self.port, channel=self.channel, subtype=self.subtype,
        )


@dataclass
class DoorConfig:
    """Door line A->B plus a point on the shop side of it."""

    point_a: tuple[int, int] = (435, 569)
    point_b: tuple[int, int] = (735, 424)
    inside_point: tuple[int, int] = (764, 599)
    reference_size: tuple[int, int] = REFERENCE_SIZE
    # Detection band around the line, in reference pixels.  Larger than the old
    # 220 px: a too-tight ROI is the main reason tracks were shredded at its edge.
    roi_padding: int = 320
    # Signed distance (reference px) a foot point must clear to count as a side.
    # Two thresholds, so jitter inside the band never produces an event.
    side_threshold: float = 18.0


@dataclass
class DetectorConfig:
    weights: str = "models/yolo26x-seg.pt"
    # "segment" for the shipped big model; a small model fine-tuned via
    # retail_analytics/annotate is normally plain "detect" -- set this to
    # match whatever scripts/train_detector.py produced.
    task: str = "segment"
    imgsz: int = 960
    confidence: float = 0.25       # was 0.08: that flooded the tracker with noise
    iou: float = 0.7
    max_detections: int = 40
    retina_masks: bool = True
    half: bool = True
    warmup_iterations: int = 2
    # Detect on the whole frame instead of the door ROI. The ROI crop exists to
    # keep the big model affordable; once a fine-tuned nano/small model is fast
    # enough, this removes it and the whole shop is seen, not just the doorway.
    full_frame: bool = False


@dataclass
class TrackerConfig:
    reid_weights: str = "models/osnet_x0_25_msmt17.pt"
    with_reid: bool = True
    # A weak detection may EXTEND a track (low) but must be strong to CREATE one
    # (new_track).  The old config used 0.08 for both, so every noise blob became
    # a fresh ID -- that is the "ragged tracks" symptom.
    track_high_thresh: float = 0.35
    track_low_thresh: float = 0.08
    new_track_thresh: float = 0.55
    track_buffer_seconds: float = 6.0
    match_thresh: float = 0.80
    proximity_thresh: float = 0.60
    appearance_thresh: float = 0.45
    second_match_thresh: float = 0.30
    unconfirmed_match_thresh: float = 0.42
    unconfirmed_emb_scale: float = 2.5
    removed_stracks_buffer: int = 500
    use_cmc: bool = False
    # Re-attach a freshly born track to a recently lost one (see models/stitcher.py).
    stitch_enabled: bool = True
    stitch_max_gap_seconds: float = 4.0
    stitch_max_distance_px: float = 260.0
    stitch_max_appearance_distance: float = 0.35


@dataclass
class ClassifierConfig:
    weights: str = "models/best_model.pt"
    image_size: int = 256
    background_strength: float = 0.20
    mask_threshold: int = 20
    mask_dilate_kernel: int = 7
    mask_blur_kernel: int = 11
    ema_alpha: float = 0.25
    log_odds_limit: float = 10.0
    staff_threshold: float = 0.80
    max_hz: float = 3.0
    # Quality gates: a crop that fails these produces a meaningless logit, and
    # the EMA would bake that mistake into the track forever.
    min_box_height: int = 90
    min_box_width: int = 34
    min_mask_fill: float = 0.12       # mask area / box area
    min_sharpness: float = 12.0       # variance of Laplacian
    border_margin: int = 4            # reject boxes touching the ROI edge
    # Locking: only freeze a role once the evidence is both strong and plentiful.
    min_samples_to_lock: int = 6
    lock_confidence: float = 0.90
    max_samples_per_track: int = 60


@dataclass
class CrossingConfig:
    """Line-crossing state machine."""

    # Samples required on the new side before an event fires.
    confirm_frames: int = 3
    # A track must have been alive this long before it may emit anything.  Kills
    # the "new ID born inside the ROI immediately reports an exit" pattern that
    # dominated the old entrance_events.csv.
    min_track_age_frames: int = 6
    # Foot-point EMA: raw bbox bottoms jitter by tens of pixels between frames.
    foot_smoothing: float = 0.45
    # Perpendicular travel (reference px) required between the two committed
    # positions.  Must exceed 2 * door.side_threshold, otherwise committing to
    # opposite sides already satisfies it and the gate does nothing.
    min_travel_px: float = 55.0
    cooldown_seconds: float = 2.0
    # An exit from a track we never saw enter is still reported, but flagged.
    flag_unmatched_exits: bool = True
    track_ttl_frames: int = 900
    # Handover: a new track id that appears where one just vanished inherits its
    # crossing state.  Without this an id switch during a crossing loses the
    # event entirely -- the successor has no committed side and zero age, so
    # both the side-change and minimum-age tests reject it.
    handover_enabled: bool = True
    handover_max_distance_px: float = 200.0   # reference px
    handover_max_gap_frames: int = 45         # ~1.8 s at 25 fps


@dataclass
class RecordingConfig:
    """Two independent recorders.

    ``continuous`` is the old segmented always-on recorder.  ``occupancy`` is the
    new one: it only holds a file open while customers are inside the shop.
    """

    # "occupancy": one file per visit, recorded only while a customer is
    # inside -- the cheapest mode that still yields real footage to harvest
    # detector/classifier training data from later.  Bounded by the retention
    # settings below so it cannot fill the disk; "off" turns it back off
    # entirely and "continuous" records around the clock regardless of
    # occupancy (~3 GB/hour on this footage -- usually not worth it, since an
    # empty shop has nobody to annotate).
    mode: str = "occupancy"          # off | continuous | occupancy | both
    width: int = 1280
    fps: float = 25.0
    # mp4v is ~7.6x smaller than MJPG at the same visual quality on this footage
    # (3.0 vs 22.9 GB per recorded hour at 1280x720).  Use MJPG only if a tool
    # downstream needs every frame independently decodable.
    codec: str = "mp4v"              # mp4v -> .mp4, MJPG -> .avi
    # NOTE: cv2.VIDEOWRITER_PROP_QUALITY is ignored by the FFmpeg backend in
    # OpenCV 4.14 for both codecs; it is kept for builds that do honour it.
    quality: int = 95
    segment_minutes: int = 30
    queue_frames: int = 120
    annotate: bool = False           # occupancy sessions default to clean video
    # Seconds of video kept in memory so a visit recording starts BEFORE the
    # customer crossed the line.
    pre_roll_seconds: float = 6.0
    post_roll_seconds: float = 20.0
    max_session_minutes: int = 60    # 0 = no limit
    # Ignore staff-only presence: recording is about customers.
    staff_keeps_recording: bool = False

    # Retention: applied every few minutes while the pipeline runs, and again
    # by scripts/prune_recordings.py for a standalone/nightly pass. Oldest day
    # first; today is never removed by either limit. 0 disables that limit.
    retention_max_days: int = 14
    retention_max_gigabytes: float = 100.0
    retention_check_seconds: float = 1800.0   # how often the live pipeline re-checks


@dataclass
class SnapshotConfig:
    mode: str = "both"               # off | full | crop | both
    quality: int = 92
    crop_padding: int = 40
    queue_size: int = 64


@dataclass
class OccupancyConfig:
    # A customer whose track vanishes deep inside the shop is still inside; only
    # drop them from the count after this long with no observation at all.
    presence_timeout_seconds: float = 900.0
    # ...unless we never saw them again anywhere, in which case a shorter grace
    # applies when the track died near the door.
    near_door_timeout_seconds: float = 45.0
    count_passersby: bool = False


@dataclass
class ApiConfig:
    """Outbound push (ApiSink) and the local read API."""

    push_enabled: bool = False
    push_url: str = "https://example.invalid/api/v1/cctv/events"
    push_token_env: str = "RA_API_TOKEN"
    push_timeout_seconds: float = 5.0
    push_batch_size: int = 20
    push_flush_seconds: float = 5.0
    push_max_retries: int = 4
    push_replay_seconds: float = 60.0   # how often to retry the disk spool
    spool_dir: str = "spool"
    serve_host: str = "127.0.0.1"
    serve_port: int = 8080
    site_id: str = "shop-001"


@dataclass
class OutboxConfig:
    """On-disk audit trail of what the CRM was given.

    Holds only what goes over the wire: the multipart fields plus the two
    JPEGs.  The images are hard-linked from the snapshot store, so keeping both
    trees costs one copy of the bytes rather than two.
    """

    enabled: bool = True
    dir: str = "crm_outbox"
    save_payload: bool = True        # card.json with the exact form fields
    save_photo: bool = True
    save_crop: bool = True
    link_instead_of_copy: bool = True
    # Retention, applied oldest-first every time a card is written.
    # 0 disables that particular limit.
    max_days: int = 14
    max_cards: int = 5000
    max_megabytes: int = 2048


@dataclass
class CrmConfig:
    """Refloor CRM "Camera Cards" integration.

    Contract: https://crm.refloor-nsk.ru/pub/docs/cam/ (openapi.yaml).
    POST multipart/form-data, Bearer token, fields tt/camera/role/time
    (+ optional probability/event) and photo/crop as file uploads.
    """

    enabled: bool = False
    base_url: str = "https://crm.refloor-nsk.ru"
    add_path: str = "/pub/api/camera-cards/add/"
    update_path: str = "/pub/api/camera-cards/update/"
    # Paste the token here OR (better) put RA_CRM_TOKEN in .env -- env wins.
    token: str = ""
    token_env: str = "RA_CRM_TOKEN"

    tt: str = "NSK-01"               # trade point code, as the CRM knows it
    camera_code: str = "cam-1"       # camera code, as the CRM knows it

    # Which crossings become cards.
    send_entry: bool = True
    send_exit: bool = True
    # Send every confirmed crossing, including an exit whose entry we never saw.
    # The tracker loses identity far more often than the crossing detector
    # produces a false event, so discarding these loses real exits and makes the
    # in/out count drift.  The `unmatched` flag is kept for diagnostics.
    skip_unmatched_exits: bool = False
    send_roles: tuple[str, ...] = ("staff", "customer", "passerby", "unknown")

    # The API enum is employee/guest only, so every internal role maps onto one.
    role_map: dict = field(default_factory=lambda: {
        "staff": "employee", "customer": "guest",
        "passerby": "guest", "unknown": "guest",
    })
    # `event` is a free-text code in the API; these match its own examples.
    event_map: dict = field(default_factory=lambda: {"entry": "detect", "exit": "left"})

    attach_photo: bool = True        # annotated full frame -> photo
    attach_crop: bool = True         # person crop -> crop
    # Snapshots are encoded on a background thread, so the file may not exist
    # the instant the event fires.
    snapshot_wait_seconds: float = 8.0
    max_file_bytes: int = 10 * 1024 * 1024      # the API's documented limit

    timeout_seconds: float = 20.0
    max_retries: int = 4
    retry_backoff_seconds: float = 1.0
    spool_dir: str = "crm_spool"
    replay_seconds: float = 60.0
    verify_tls: bool = True
    # Log and record the exact multipart payload instead of sending it.
    dry_run: bool = False
    outbox: OutboxConfig = field(default_factory=OutboxConfig)


@dataclass
class OutputConfig:
    root: str = "runs/live"
    events_csv: str = "entrance_events.csv"
    events_jsonl: str = "entrance_events.jsonl"
    sessions_csv: str = "visit_sessions.csv"
    tracks_csv: str = "track_summary.csv"
    preview_fps: float = 4.0
    preview_quality: int = 92
    summary_interval_seconds: float = 60.0
    # A small file rewritten periodically, so a watchdog (or a person) can tell
    # a live process from a hung one without reading the log.
    heartbeat_file: str = "heartbeat.json"
    heartbeat_seconds: float = 30.0


@dataclass
class RuntimeConfig:
    duration_seconds: float = 0.0    # 0 = run until stopped
    max_fps: float = 0.0             # 0 = process every frame the camera gives
    display: bool = False
    log_level: str = "INFO"
    stats_every_frames: int = 200
    reconnect_delay_seconds: float = 2.0
    # Robustness test: force a fresh identity for every track every N processed
    # frames, simulating a tracker that cannot hold anyone.  Counting should be
    # unaffected.  0 = off.  See scripts/verify_counting.py.
    id_scramble_frames: int = 0

    # Operating hours: outside [start, end) the process exits (not idles) so the
    # GPU is fully released for anything else that needs it, and relaunches
    # itself into a lightweight wait -- no models loaded, no VRAM held -- until
    # the window opens again.  end == start means run around the clock.
    operating_hours_enabled: bool = False
    operating_start_hour: int = 10
    operating_end_hour: int = 21


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    door: DoorConfig = field(default_factory=DoorConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    crossing: CrossingConfig = field(default_factory=CrossingConfig)
    recording: RecordingConfig = field(default_factory=RecordingConfig)
    snapshots: SnapshotConfig = field(default_factory=SnapshotConfig)
    occupancy: OccupancyConfig = field(default_factory=OccupancyConfig)
    api: ApiConfig = field(default_factory=ApiConfig)
    crm: CrmConfig = field(default_factory=CrmConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    models_root: str = "models"

    # ---- resolved paths -------------------------------------------------
    def resolve(self, path: str | Path) -> Path:
        path = Path(path)
        return path if path.is_absolute() else (REPO_ROOT / path)

    @property
    def output_root(self) -> Path:
        return self.resolve(self.output.root)

    def model_path(self, relative: str) -> Path:
        candidate = self.resolve(relative)
        if candidate.exists():
            return candidate
        # Fall back to models_root so a config may name just the file.
        return self.resolve(Path(self.models_root) / Path(relative).name)


_TUPLE_FIELDS = {"point_a", "point_b", "inside_point", "reference_size", "send_roles"}


def _coerce(value: Any, name: str) -> Any:
    if name in _TUPLE_FIELDS and isinstance(value, (list, tuple)):
        return tuple(value)
    return value


def _apply(instance: Any, data: dict) -> Any:
    """Recursively overlay a dict onto a dataclass instance."""
    known = {f.name: f for f in fields(instance)}
    for key, value in (data or {}).items():
        if key not in known:
            raise KeyError(f"Unknown config key {key!r} in {type(instance).__name__}")
        current = getattr(instance, key)
        if is_dataclass(current) and isinstance(value, dict):
            _apply(current, value)
        else:
            setattr(instance, key, _coerce(value, key))
    return instance


def load_dotenv(path: Path | None = None) -> None:
    """Minimal .env loader; real deployments can use python-dotenv instead."""
    path = path or (REPO_ROOT / ".env")
    if not path.exists():
        return
    # utf-8-sig strips a leading BOM if present -- PowerShell's
    # `Out-File -Encoding utf8` writes one, and without this the first key in
    # the file silently becomes "\ufeff<KEY>" and is never found.
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


RECORDING_MODES = ("off", "continuous", "occupancy", "both")
SNAPSHOT_MODES = ("off", "full", "crop", "both")


def validate(config: AppConfig) -> AppConfig:
    """Catch the config mistakes that would otherwise fail silently at runtime."""
    # YAML 1.1 reads bare `off`/`on`/`yes`/`no` as booleans, so `mode: off`
    # arrives here as False and every `mode == "off"` check would miss it.
    for section, field_name, allowed in (
            (config.recording, "mode", RECORDING_MODES),
            (config.snapshots, "mode", SNAPSHOT_MODES)):
        value = getattr(section, field_name)
        if value is False:
            setattr(section, field_name, "off")
            continue
        if not isinstance(value, str) or value not in allowed:
            raise ValueError(
                f"{type(section).__name__}.{field_name} is {value!r}; expected one of "
                f"{allowed}. If you wrote `mode: off` in YAML, quote it as `\"off\"`.")

    if config.crossing.min_travel_px < 2 * config.door.side_threshold:
        # Committing to opposite sides already guarantees 2 * side_threshold of
        # separation, so a smaller travel gate can never reject anything.
        LOGGER.warning(
            "crossing.min_travel_px (%.1f) <= 2 * door.side_threshold (%.1f): "
            "the travel gate will never reject a crossing",
            config.crossing.min_travel_px, 2 * config.door.side_threshold)
    return config


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> AppConfig:
    load_dotenv()
    config = AppConfig()
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    if path.exists():
        if yaml is None:
            raise RuntimeError("PyYAML is required to read a config file")
        _apply(config, yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    if overrides:
        _apply(config, overrides)

    config.crm.token = os.environ.get(config.crm.token_env, config.crm.token)
    config.crm.base_url = os.environ.get("RA_CRM_URL", config.crm.base_url)
    config.crm.tt = os.environ.get("RA_CRM_TT", config.crm.tt)
    config.crm.camera_code = os.environ.get("RA_CRM_CAMERA", config.crm.camera_code)

    env_key = f"RA_CAM_{config.camera.name.upper()}_PASSWORD"
    config.camera.password = os.environ.get(env_key, config.camera.password)
    config.camera.user = os.environ.get(
        f"RA_CAM_{config.camera.name.upper()}_USER", config.camera.user)
    config.camera.ip = os.environ.get(
        f"RA_CAM_{config.camera.name.upper()}_IP", config.camera.ip)
    return validate(config)
