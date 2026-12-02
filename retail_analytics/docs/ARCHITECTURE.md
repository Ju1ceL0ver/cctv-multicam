# Architecture

## Layers

| layer | module | responsibility |
|---|---|---|
| config | `config.py` | one typed tree, YAML + env, no credentials in source |
| capture | `pipeline/source.py` | RTSP with reconnect and newest-frame-only; file replay |
| detect | `models/detector.py` | YOLO-seg on the door ROI, boxes returned in frame coords |
| track | `models/tracker.py`, `models/stitcher.py` | BoT-SORT + ReID, then global-id stitching |
| classify | `models/classifier.py`, `pipeline/roles.py` | dual-view ResNet-18 + quality gating + evidence fusion |
| decide | `pipeline/crossing.py`, `pipeline/occupancy.py` | who crossed, who is inside |
| act | `recording/`, `snapshots.py` | visit recording, crossing JPEGs |
| emit | `sinks/` | CSV, JSONL, HTTP push with spooling |
| serve | `api/` | read API over the JSONL output |
| offline | `offline/segment_video.py` | full-frame pass over visit recordings |
| data | `dataset/`, `training/` | collect, label, train |

Only detection and classification touch the GPU on the main thread. Video
encoding, JPEG encoding and HTTP all run on their own threads with bounded
queues, so a slow disk or a dead endpoint cannot stall analytics.

## Coordinate systems

There are three, and mixing them up was a source of bugs in the old code:

* **reference** — 1920×1080, what the door line is authored against;
* **frame** — what the camera actually delivers (2560×1440 here);
* **ROI** — the door crop the detector runs on.

`geometry.build_geometry` scales the line from reference to frame once.
`PersonDetector.detect` adds the ROI offset to every box before returning, so
**everything downstream works in frame coordinates**. The tracker is given the
full frame and frame-coordinate boxes, so its ReID crops and its motion model
agree with the geometry. Only the segmentation masks stay in ROI coordinates
(they are only ever used against their own box, via `Detections.mask_in_frame`).

## Why the old pipeline was inaccurate

### 1. One-frame sign flips became events

```python
# old retail_realtime.py
side = side_of_line(foot, roi_a, roi_b, roi_inside)
if side and state.last_side and side != state.last_side and cooldown_ok:
    event = "entry" if side == 1 else "exit"
```

`foot` is the raw bottom-centre of a bounding box. That point moves tens of
pixels between frames when feet are occluded, when the mask clips, or when two
people overlap. A single flip was enough. The evidence is in the old
`entrance_events.csv`: almost every row is `exit` with `role=passerby` — a track
born on the shop side of the line, twitching once, and being logged as somebody
leaving a shop they were never in.

The replacement (`pipeline/crossing.py`) requires all of:

| gate | why |
|---|---|
| foot-point EMA (`foot_smoothing`) | removes per-frame bbox jitter |
| hysteresis band (`side_threshold`) | no side is assigned near the line |
| `confirm_frames` consecutive samples | one bad frame cannot commit a side |
| `min_track_age_frames` | a track born mid-crossing cannot immediately emit |
| travel gate (`min_travel_px`) | measured from the **furthest** point reached on the old side, so the reference cannot creep toward the line |
| `cooldown_seconds` | wall-clock, so it is correct at any FPS |

`min_travel_px` must exceed `2 × side_threshold`. Below that, committing to
opposite sides already satisfies it and the gate silently does nothing — that
was true of the first version of this code and is why the default is 55, not 26.

### 2. The tracker manufactured identities

```yaml
# old inference.py
YOLO_CONFIDENCE:    0.03      # then 0.08 in retail_realtime
new_track_thresh:   0.08
track_high_thresh:  0.08
```

With `new_track_thresh` at 0.08 every noise blob became a person. Three hours of
cam1 footage produced track IDs up to 3922. Downstream that means one visitor is
counted as many, and role evidence never accumulates because each fragment
starts from zero.

Fixed in three places:

* `new_track_thresh: 0.55` — creating an identity now requires a real detection,
  while `track_low_thresh: 0.08` still lets a weak detection **extend** an
  existing track. Splitting those two thresholds is the single biggest win.
* `roi_padding` 220 → 320 reference px. The old ROI was ~986×779 of a 2560×1440
  frame; people were lost at its edge and re-acquired as new IDs.
* `models/stitcher.py` re-attaches a newborn track to a recently lost one when
  time, predicted position and ReID appearance all agree, and exposes a stable
  `global_id`. Roles, crossing history and occupancy are merged across the join,
  so a stitch does not lose accumulated evidence.

### 3. The classifier's accuracy was measured wrong

`train.py` used `train_test_split(samples, shuffle=True, stratify=labels)` over
individual crops. Crops come from consecutive frames, so the same person in the
same clothes under the same light landed in both halves. Reported test accuracy
was 96.9% with AUC 0.993; in production `staff_probability` was ~0.002 for
everybody, real staff included.

`training/data.py` splits by **capture session** (`cam1/2026-08-02`), parsed out
of the filename, and asserts no group crosses the split. The resulting number is
lower and actionable.

Serving was also hurt by the class/camera imbalance: cam2 contributes ~60% of
the staff crops but the live pipeline runs on cam1, so the model could partly
learn "cam2 ⇒ staff". `docs/IMPROVEMENTS.md` covers what to collect next.

### 4. Role locking was premature

The old code classified a track twice a second for its first five seconds and
then froze the answer forever. A person occluded or far away during those five
seconds was mislabelled for their whole visit. Now:

* crops are **quality gated** first — too small, ROI-clipped, mask-less or
  blurred crops are rejected before inference, because a meaningless logit gets
  baked into the EMA permanently;
* a role locks only after `min_samples_to_lock` **usable** samples *and*
  `lock_confidence`; otherwise the EMA keeps updating.

## Counting is the core; identity is a layer on top

The tracker holds a person reliably for the second or two of a doorway crossing
and much less reliably across a whole visit. Counting people in and out must not
inherit that weakness, so two things keep it independent of identity.

**Crossing-state handover.** When a track id vanishes and a new one appears in
the same place, the new one inherits the old one's crossing state
(`pipeline/crossing.py`, `begin_frame` / `_adopt`). Without it, an id switch in
the middle of a crossing loses the event outright — the successor starts with no
committed side and zero age, so both the side-change test and the minimum-age
test reject it. The gate is spatial and short-lived (200 reference px, ~1.8 s):
to keep counting we only need to believe this is the same *body* still moving
through the doorway, not to know who it is. Retirement happens at the *start* of
a frame, not after N frames, because the successor appears immediately.

**Net counting.** Occupancy is entries minus exits, floored at zero — not the
size of a set of track ids. The set undercounts the moment identity churns and
overcounts when ids linger after their owner has left. `customer_count()`
therefore returns the net; the tracked set is kept only for naming who is
inside.

**What is still required.** Counting does not need identity, but it is not
identity-free magic either: direction cannot be known from a single frame, so a
*short local* track through the doorway is still needed. Concretely, a crossing
is counted when all of these hold:

| requirement | default | what breaks it |
|---|---|---|
| the detector sees the person | `conf >= 0.25` | heavy occlusion, darkness |
| the tracker gives *some* id | `new_track_thresh 0.55` | a very weak detection all the way through |
| 3 samples committed on each side | `confirm_frames: 3` | see the framerate note below |
| track age (inherited) | `min_track_age_frames: 6` | — |
| perpendicular travel | `min_travel_px: 55` | someone loitering in the doorway |

The id may change as often as it likes throughout. `scripts/verify_counting.py`
replays a clip twice, the second time forcing a brand-new identity every N
frames, and asserts the counts match.

**The gates are counted in frames, so the achieved AI framerate sets how long a
person must stay visible.** At 25 fps that is about 0.24 s — no walker is that
fast. At 5 fps it becomes 1.2 s, and a brisk walk through the door can pass
without ever being sampled three times on each side. The runner logs a warning
when that window exceeds a second, and reports it as `min_visible_seconds` in
`heartbeat.json`. If it climbs, lower `detector.imgsz` before touching the gates.

For the same reason, **an exit is reported even when we never saw that person
enter**. An earlier version of this code dropped those as tracking artefacts.
That was wrong: the state machine above already removes the spurious events at
source, so what remains is mostly real exits whose entry was lost to identity
churn — and dropping them makes the in/out count drift upward forever. They are
still flagged `unmatched` for diagnostics.

## Occupancy and recording

Presence, used only for naming who is inside, fails safe: when we are unsure
whether somebody left, they stay in the set. Two timeouts express this:

* a track last seen **deep inside** the shop keeps its presence for
  `presence_timeout_seconds` (900 s) — leaving the door camera's view is normal;
* a track last seen **at the door** expires after `near_door_timeout_seconds`
  (45 s) — it most likely walked out and was lost during the crossing.

`recording/occupancy_recorder.py` is a four-state machine:

```
IDLE ──first customer enters──► RECORDING ──occupancy hits 0──► DRAINING
  ▲                                 ▲                              │
  └────── post-roll elapsed ────────┴──── a customer returns ──────┘
```

A `FrameRing` holds the last `pre_roll_seconds` of video (already downscaled to
the recording width, so a 6 s pre-roll costs megabytes rather than gigabytes)
and is flushed into the file on the IDLE→RECORDING edge. The recording therefore
starts *before* the customer crossed the line. `max_session_minutes` bounds the
damage if occupancy ever gets stuck (0 disables the bound).

Codec choice matters more than it looks. Measured on this footage at 1280x720:

| codec | size | per recorded hour |
|---|---:|---:|
| MJPG | 63.7 MB / 10 s | 22.9 GB |
| mp4v | 8.4 MB / 10 s | 3.0 GB |

The default is therefore `mp4v`, not the `MJPG` the old code used. Note also
that `cv2.VIDEOWRITER_PROP_QUALITY` is **ignored** by the FFmpeg backend in
OpenCV 4.14 — MJPG at quality 95 and at quality 80 produce byte-identical files —
so the old `--record-quality` flag never did anything. JPEG quality for
*snapshots* does work, because that goes through `IMWRITE_JPEG_QUALITY`.

## Offline pass

The live pass is deliberately cheap: it only looks at the door ROI. The heavy
full-frame segmentation runs afterwards, over just the minutes a customer was
actually in the shop:

```bash
python scripts/run_offline.py --sessions
```

Per video it writes `<name>_segmented.avi` (mask overlay + role labels),
`<name>_tracks.json` (one record per person: first/last frame, role, staff
probability, sample count) and `<name>_timeline.json` (per-frame boxes). It
reuses the same detector, tracker, classifier and role logic as the live runner,
so the two can no longer drift apart — which they had.

## Failure handling

| failure | behaviour |
|---|---|
| RTSP drops | reader thread reconnects; tracker state is preserved |
| inference falls behind | newest-frame-only read; stale frames are skipped, not queued |
| CSV locked by Excel | retried five times, then logged |
| CSV header changed | old file is rotated aside rather than misaligned |
| preview file locked | skipped; never raises into the loop |
| snapshot queue full | that snapshot is dropped and logged; analytics keeps its frame budget |
| video queue full | blocks — a recording that silently skips frames would lie about the visit |
| API endpoint down | batches spool to disk and replay on the next flush or restart |
