# Improvement options, ranked

What is already fixed in this repo is in `ARCHITECTURE.md`. This is the *menu* —
what could be done and what each option is worth. For the sequenced work list
with acceptance criteria, see [TODO.md](TODO.md); the tier numbers below are
cross-referenced from there.

Ordered by expected accuracy gained per hour of work. Estimates assume the
existing RTX 3060 box.

---

## Tier 1 — do these first

### 1.1 Re-measure the classifier honestly, then retrain

**Effort:** 1 hour to measure, an afternoon to retrain. **Impact:** the largest
single unknown in the system.

```bash
python scripts/train_classifier.py --dataset data/demo_cctv \
    --holdout-groups cam1/2026-08-07 cam2/2026-08-07 --epochs 15
```

The 96.9% figure in `training_output_dual_resnet18/history.csv` was measured on
a leaked split. Until the group-aware number is known, every other tuning
decision is guesswork. Expect something in the 75–88% balanced-accuracy range.

Then look at the confusion matrix per camera. The dataset is skewed:

| | cam1 | cam2 |
|---|---:|---:|
| customer crops | 1135 | 517 |
| staff crops | 520 | 777 |

Live inference runs on cam1, where staff are the minority class and mostly come
from three June videos. That, not the architecture, is the likeliest reason live
`staff_probability` collapsed.

### 1.2 Collect a staff-balanced cam1 set

**Effort:** a week of passive collection. **Impact:** high.

`scripts/collect_dataset.py` now rejects unusable crops at capture time, so the
labelling queue is worth working through. Target ≥ 400 cam1 staff crops spread
over ≥ 6 distinct days, ideally with staff shift changes so the model sees more
than two uniforms. Keep at least two whole days as a permanent holdout that is
never trained on.

### 1.3 Uniform colour as an explicit feature

**Effort:** half a day. **Impact:** high if staff wear a consistent uniform.

A dual-view ResNet-18 over 3k crops is doing a lot of work to learn "blue polo
shirt". Compute the median HSV of the torso region (upper 40% of the mask) and
feed it to the head alongside the two ResNet embeddings. It is cheap, it is
interpretable, and it degrades gracefully. If the uniform is truly distinctive,
a colour-histogram baseline is worth building first purely as a sanity check on
what the network is achieving.

### 1.4 Tune the crossing gates against labelled ground truth

**Effort:** a day. **Impact:** directly measurable.

Take two hours of recorded video, count entries and exits by hand, then sweep
`confirm_frames`, `side_threshold`, `min_travel_px` and `foot_smoothing`
offline:

```bash
python scripts/run_live.py --source recording.avi --output-dir runs/sweep_01 \
    --record off --snapshots off
```

Report precision/recall per direction. Right now these constants are principled
but unvalidated; ground truth turns them from guesses into settings.

---

## Tier 2 — solid wins

### 2.1 Use the mask, not the bounding box, for the foot point

The bottom-centre of a bbox is wrong whenever the box includes a shadow, a bag
or a second overlapping person. The lowest point of the **segmentation mask**
along the person's vertical axis is far more stable, and the masks are already
computed. Roughly: take the mask's lowest 5% of rows, use the median x. Expect a
visible drop in false crossings from people standing near the line.

### 2.2 Ground-plane homography

The current line test is in image space, so the same physical displacement means
different pixel counts near and far. Calibrate a homography from four floor
points to a metric ground plane, then run the crossing test in metres. This
makes `min_travel_px` a real distance (e.g. 0.4 m), makes speed available as a
feature, and makes the geometry transferable to a second camera without
re-tuning. Half a day with a tape measure.

### 2.3 Direction-of-motion gate

A person walking *along* the line and one walking *through* it produce similar
perpendicular displacements when a box is noisy. Require the velocity vector's
component normal to the line to dominate at the moment of crossing. Cheap, and
kills a whole class of false positives from people loitering at the doorway.

### 2.4 Entry/exit reconciliation

Every entry should eventually be matched by an exit. Track unmatched pairs and
surface the ratio as a health metric — `GET /api/v1/counts` already reports
`unmatched_exits`. A rising unmatched rate is the earliest signal that tracking
has degraded (new lighting, a moved camera, a dirty lens), long before anybody
notices the numbers are wrong.

### 2.5 Cross-camera identity

`cam2` currently only collects training data. Sharing the ReID gallery between
cameras would let a person who leaves cam1's view be re-identified in cam2, which
both fixes occupancy for large shops and gives dwell-time-per-zone. This is the
natural extension of `models/stitcher.py` — the same three gates, keyed on a
shared gallery instead of one tracker's lost list.

---

## Tier 3 — performance

Measured on the existing box, from `inference/bench_*.json`. Current live
throughput is bounded by YOLO on the door ROI.

| change | effect | cost |
|---|---|---|
| **TensorRT FP16 engine** for the detector | 2–3× detector throughput | `scripts/` equivalent of the old `export_yolo_l_trt.py`; static batch, ~1 h |
| **Smaller detector** (`yolo26m-seg`, `yolo26l-seg`) | 1.5–2× | needs a mAP check on your own crops; the `x` model is likely overkill for a fixed doorway |
| `retina_masks: false` | ~10–15% | masks get coarser; check the classifier's mask-fill gate still passes |
| **Batch the classifier across frames** | fewer, larger GPU calls | it already batches within a frame; a 2–3 frame buffer would help at high occupancy |
| **`torch.compile` the classifier** | 10–20% | first call is slow; pin the input shape |
| **INT8 ReID** | frees GPU for the detector | OSNet x0.25 is already tiny; measure before bothering |

Do not optimise before 1.4: a faster pipeline that produces the wrong events is
not an improvement.

---

## Tier 4 — architecture and operations

### 4.1 Replace JSONL with SQLite

`api/store.py` re-reads whole files per request. That is fine at hundreds of
events per day and wrong at tens of thousands. `JsonlStore` is deliberately the
only thing that knows the storage format — a `SqliteStore` with the same five
methods is a drop-in, and `server.py` does not change. Do this when the API gets
its first real consumer, not before.

### 4.2 FastAPI + OpenAPI

Flask was chosen because it is already installed on the box. Once the payload
schema is agreed with the consumer, FastAPI gives typed request/response models
and a generated OpenAPI document for free — worth it precisely because the
schema is currently a stub.

### 4.3 Run as a service

The pipeline is currently started by hand. On Windows, NSSM or a Scheduled Task
with `--duration 0`; a health check on `GET /health` plus a restart on exit gets
you unattended operation. The spool directory already makes restarts safe.

### 4.4 Health metrics

Emit AI FPS, dropped frames, queue depths, reconnect count, stitch count and
unmatched-exit ratio to the API. `RealtimeRunner._tick` already logs all of them;
exposing them as `GET /api/v1/health/metrics` costs an hour and makes remote
diagnosis possible.

### 4.5 Multi-camera configuration

`configs/default.yaml` describes one camera. The natural shape is
`configs/cam1.yaml`, `configs/cam2.yaml` and one process per camera — the code
already supports it via `--config`, so this is a packaging decision rather than a
code change. One process per camera keeps a GPU stall on one stream from
affecting the other.

---

## Deliberately not recommended

* **Training a bespoke person detector.** The COCO-pretrained YOLO is not the
  bottleneck; identity and event logic are.
* **A larger classifier backbone.** With ~4k crops from ~9 capture sessions, more
  capacity buys more overfitting. Fix the data first (1.2).
* **Pose estimation for crossing detection.** Real improvement over 2.1, but
  several times the GPU cost for a doorway that a mask foot point handles.
