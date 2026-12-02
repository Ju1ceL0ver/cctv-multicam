# TODO

Concrete tasks, in the order they should be done. Each has **why**, **where**,
**how** and **done when** — so any of them can be picked up without re-deriving
the context.

`IMPROVEMENTS.md` is the reasoning and the menu of options; this file is the
work list. Effort estimates assume the existing RTX 3060 Windows box.

Status legend: `[ ]` not started · `[~]` in progress · `[x]` done

---

# Phase 0 — Before anything else (security + trust)

## [ ] 0.1 Rotate the camera password — 15 min, blocking

**Why.** The old `cam1.py` carried `Reflor!2024!!` as a literal in the source, and
that file has been copied into notebooks, checkpoints and a `.zip`. The new repo
reads the password from `.env`, but that does not un-leak the old one. Anyone
with a copy of any old file has RTSP access to the shop cameras.

**Where.** Camera web UI for `192.168.99.241` and `192.168.99.242`, then
`retail_analytics/.env`.

**How.**
1. Change the password on both cameras.
2. `copy .env.example .env` and fill in the new value:
   ```
   RA_CAM_CAM1_PASSWORD=<new>
   RA_CAM_CAM2_PASSWORD=<new>
   ```
3. Verify nothing else still holds it:
   ```bash
   findstr /S /I /C:"Reflor" C:\Users\ArykovAA\cctv_ai\*
   ```
4. Scrub or delete the old copies that turn up (`cam1.py`,
   `collect_dataset.py`, `.ipynb_checkpoints`, `old.zip`, the `Untitled*.ipynb`
   notebooks).

**Done when.** The grep returns nothing outside `.env`, and
`python scripts/run_live.py --duration 30` connects with the new credential.

> Also confirm the cameras are not reachable from outside the shop LAN. If they
> are port-forwarded, that is a separate and larger problem.

## [ ] 0.2 Decide what happens to the old scripts — 30 min

**Why.** Two copies of the same logic will drift, and the next person will not
know which one is live. `docs/MIGRATION.md` already maps old → new.

**How.** Move `cam1.py`, `collect_dataset.py`, `label.py`, `online_labeler.py`,
`train.py`, `inference/inference.py`, `inference/retail_realtime.py` into
`cctv_ai/_legacy/` (keep them — they are the reference for anything that looks
wrong), and put a one-line `README` there pointing at `retail_analytics/`.

**Done when.** Nothing outside `_legacy/` imports them, and it is obvious from
the directory listing which tree is current.

## [ ] 0.3 Put the repo under git — 20 min

**Why.** Every change from here on is a tuning decision that needs to be
revertable, and there is currently no history at all.

**How.**
```bash
cd C:\Users\ArykovAA\cctv_ai\retail_analytics
git init && git add -A && git commit -m "Unified retail entrance analytics"
```
`.gitignore` already excludes weights, `data/`, `runs/`, `.env` and media.

**Done when.** `git status` is clean and `git log` has one commit. Check the
first commit does **not** contain `.env` or any `.pt` file.

---

# Phase 1 — Establish real numbers (do before any tuning)

Everything in Phase 2 is guesswork until these are done. Nothing here changes
behaviour; it all measures it.

## [ ] 1.1 Retrain the classifier on the leak-free split — 1 h setup, ~1 h run

**Why.** `training_output_dual_resnet18/history.csv` reports 96.9% test accuracy
and AUC 0.993, measured with `train_test_split(shuffle=True)` over individual
crops. Crops come from consecutive video frames, so the same person in the same
clothes was in both halves. In production that model scored
`staff_probability ≈ 0.002` for everybody, real staff included. **The current
number is not usable for any decision.**

**Where.** `retail_analytics/training/data.py` (`group_split`),
`scripts/train_classifier.py`.

**How.**
```bash
python scripts/train_classifier.py ^
    --dataset C:\Users\ArykovAA\cctv_ai\demo_cctv ^
    --output-dir runs\classifier_v2 ^
    --epochs 15 --batch-size 32
```
The split is by capture session; the run asserts no group crosses it and prints
the group lists. Then read `runs/classifier_v2/summary.json`.

**Done when.** You have a **balanced accuracy on held-out capture sessions**
written down. Expect 75–88%, not 96.9% — a much lower number here is the
measurement working, not a regression.

**Then.** Look at `history.csv` per-class columns. Three cases:
- staff recall > 0.85 → the model is fine, promote it (1.2)
- staff recall 0.5–0.85 → usable with a raised `staff_threshold`; go to 2.2
- staff recall < 0.5 → the model cannot tell staff apart on new days; 3.1 is
  the real fix and nothing else will help much

## [ ] 1.2 Promote or reject the new checkpoint — 30 min

**How.** If 1.1 beat the old model on held-out sessions:
```bash
copy runs\classifier_v2\best_model.pt models\best_model.pt
```
Keep the old one as `models/best_model_v1_leaked_split.pt` so the comparison
stays reproducible.

**Done when.** `models/best_model.pt` is a checkpoint whose accuracy you can
state and defend, and `configs/default.yaml` points at it.

## [ ] 1.3 Build a ground-truth clip set — half a day, highest leverage

**Why.** There is currently **no way to tell whether an entrance-counting change
helped**. Every threshold in `configs/default.yaml` under `crossing:` is
principled but unvalidated. This task is what converts them from guesses into
settings, and it unblocks 2.1, 2.3 and everything in Phase 4.

**How.**
1. Pick 2–3 hours of existing recordings covering a quiet period, a busy period
   and a shift change:
   ```
   cctv_ai\inference\retail_live\recordings\20260811_*_raw.avi
   ```
2. Watch them and write `data/ground_truth/<clip>.csv` by hand:
   ```csv
   frame,event,role,note
   6612,entry,customer,
   7050,exit,customer,
   9140,entry,staff,shift change
   ```
   Frame numbers, not timestamps — they survive re-encoding.
3. Note ambiguous cases in `note` (someone standing in the doorway, two people
   entering abreast, a delivery). Those are the cases worth arguing about later.

**Done when.** ≥ 40 hand-labelled events exist across ≥ 2 clips, including at
least a few staff and a few ambiguous ones.

## [ ] 1.4 Write the evaluation script — half a day

**Why.** Turns 1.3 into a number that any later change can be measured against.

**Where.** New: `scripts/evaluate_entrance.py`, plus
`tests/test_evaluate_entrance.py`.

**How.** Take a ground-truth CSV and a produced `entrance_events.csv`, match
events within a tolerance window (±2 s by default), and report:

- precision / recall / F1 **per direction** (entry, exit)
- role accuracy on matched events only
- count of unmatched exits (already a column in the events CSV)
- `abs(predicted_visitors - true_visitors) / true_visitors`

**Done when.**
```bash
python scripts/run_live.py --source <clip> --output-dir runs\eval_baseline ^
    --record off --snapshots off
python scripts/evaluate_entrance.py --truth data\ground_truth\<clip>.csv ^
    --events runs\eval_baseline\entrance_events.csv
```
prints a table, and the baseline numbers are recorded in this file:

> **Baseline (fill in):** entry P=__ R=__ · exit P=__ R=__ · role acc=__ · visitor count error=__%

---

# Phase 2 — Tune against the ground truth

Do these one at a time and re-run 1.4 after each. Record the delta.

## [ ] 2.1 Sweep the crossing thresholds — 1 day

**Where.** `configs/default.yaml` → `crossing:` and `door.side_threshold`.

**How.** Grid over the four that matter, evaluating each with 1.4:

| parameter | current | try |
|---|---|---|
| `confirm_frames` | 3 | 2, 3, 4, 6 |
| `door.side_threshold` | 18.0 | 10, 18, 28 |
| `min_travel_px` | 55.0 | 40, 55, 80 |
| `foot_smoothing` | 0.45 | 0.3, 0.45, 0.6 |

Two constraints the sweep must respect, both learned the hard way:
- `min_travel_px` **must exceed `2 × side_threshold`**, otherwise committing to
  opposite sides already satisfies it and the gate silently does nothing.
- Lower `foot_smoothing` means more lag; combined with a high `confirm_frames`
  a fast walker can cross before the state machine commits.

Script the sweep — 36 combinations is too many by hand. Each run is offline and
needs no camera.

**Done when.** The chosen values are in `configs/default.yaml` with a comment
giving the F1 they achieved, and the sweep script is committed.

## [ ] 2.2 Calibrate `staff_threshold` from a PR curve — 2 h

**Why.** `0.80` was picked before anyone knew the model's real operating range.
The right value depends on 1.1's outcome and on which error is worse: counting a
member of staff as a customer inflates visitor counts, and — because
`recording.staff_keeps_recording` is `false` — the opposite error can stop a
recording while a real customer is still in the shop.

**How.** From the 1.1 test set, plot precision/recall against threshold. Pick the
point where staff precision ≥ 0.9 (don't call customers staff) while keeping
recall as high as that allows.

**Done when.** `classifier.staff_threshold` is set from a curve, with the curve
saved to `runs/classifier_v2/threshold_curve.png`.

## [ ] 2.3 Re-check the door line and ROI — 1 h

**Why.** `door.point_a/b/inside_point` came from the old code and have never been
verified against a current frame. If the camera has been nudged since, every
event is wrong in a way no threshold can fix.

**How.**
```bash
python scripts/calibrate_door.py --save runs\door_check.jpg
```
Click A, B, then a point inside the shop. Compare the printed coordinates with
`configs/default.yaml`.

Then confirm the ROI is generous enough: run any clip and check the logged
`door ROI x=..:.. y=..:..` covers the whole approach path, not just the doorway.
Tracks dying at the ROI edge is a known cause of fragmented identities; that is
why `roi_padding` went from 220 to 320.

**Done when.** The overlay in `preview_latest.jpg` sits on the actual door frame,
and people are tracked for ≥ 1.5 s before they reach the line.

## [ ] 2.4 Measure whether stitching is helping — 2 h

**Why.** `models/stitcher.py` is new and its three gates
(`stitch_max_gap_seconds`, `stitch_max_distance_px`,
`stitch_max_appearance_distance`) are untuned. It could be over-merging two
people into one identity, which would *undercount* visitors — a failure that
looks like success in the raw event count.

**How.** The runner already logs `stitched=N`. On a ground-truth clip, compare
unique `global_id` against the true visitor count, with
`tracker.stitch_enabled: true` and `false`.

**Done when.** You know whether stitching helps on your footage, and by how
much. If it over-merges, tighten `stitch_max_appearance_distance` (0.35 → 0.25)
before disabling it.

---

# Phase 3 — Improve the data and the model

## [ ] 3.1 Collect a staff-balanced cam1 dataset — 1 week passive, 1 day labelling

**Why.** This is the single biggest lever on role accuracy. The current set:

| | cam1 | cam2 |
|---|---:|---:|
| customer crops | 1135 | 517 |
| staff crops | **520** | 777 |

Live inference runs on **cam1**, where staff are the minority and mostly come
from three June 2026 videos. The model can partly learn "cam2 ⇒ staff", which is
useless at the door.

**How.**
```bash
python scripts/collect_dataset.py --cameras cam1 --interval 8 --start-hour 9 --end-hour 20
```
The collector now rejects unusable crops at capture time (too small, clipped,
mask-less, blurred), so the labelling queue is worth working through.

Then label:
```bash
python scripts/run_labeler.py --source data\rtsp_dataset --output data\demo_cctv_v2
```

**Targets.** ≥ 400 cam1 staff crops over ≥ 6 distinct days, covering shift
changes so more than two uniforms appear. **Reserve 2 whole days as a permanent
holdout that is never trained on.**

**Done when.** `scripts/train_classifier.py --holdout-groups <those two days>`
runs, and staff recall on them is recorded here.

## [ ] 3.2 Add uniform colour as an explicit feature — half a day

**Why.** A dual-view ResNet-18 over ~3k crops is doing a lot of work to learn
"blue polo shirt". An explicit feature is cheap, interpretable and degrades
gracefully on a new person.

**How.** Compute the median HSV of the torso region (upper 40% of the
segmentation mask) and concatenate it to the two ResNet embeddings before the
head in `models/classifier.py`.

**First, build the baseline it has to beat:** a pure colour-histogram classifier
on the same split. If that alone gets close to the network, the network is not
earning its cost and 3.1 matters even more.

**Done when.** Both numbers are recorded, and the better model is promoted.

## [ ] 3.3 Close the train/serve crop gap — half a day

**Why.** Training crops come from full-resolution snapshots at `imgsz=1024`
`conf=0.30`. Live crops come from a door ROI at `imgsz=960` `conf=0.25`, of
people at a different distance and angle. Some of the production collapse is
this gap, not the split.

**How.** Two things, in order:
1. Export live crops at the moment of classification (add a debug flag to
   `pipeline/runner.py`) and eyeball them next to training crops. If they look
   materially different, that is the answer.
2. Feed a labelled subset of *live* crops into training, so the distribution the
   model is scored on is the one it serves.

**Done when.** Live and training crops are visually comparable, or the
difference is documented and fed back into 3.1.

---

# Phase 4 — Accuracy work that needs Phase 1 to measure

## [ ] 4.1 Use the mask for the foot point, not the bbox — half a day

**Why.** The bottom-centre of a bounding box is wrong whenever the box includes a
shadow, a shopping bag or an overlapping second person — exactly the situations
at a doorway. The masks are already computed and currently only used for the
classifier and the overlay.

**Where.** `retail_analytics/geometry.py` (`foot_point`), called from
`pipeline/runner.py::_handle_crossings`.

**How.** Take the mask's lowest ~5% of rows and use the median x of the set
pixels. Fall back to the bbox when the mask is empty. Add a config switch so 1.4
can measure it both ways.

**Done when.** Evaluated with 1.4 and either adopted or reverted with the number
recorded.

## [ ] 4.2 Direction-of-motion gate — 2 h

**Why.** Someone walking *along* the line and someone walking *through* it
produce similar perpendicular displacement when the box is noisy.

**How.** In `pipeline/crossing.py`, require the velocity component normal to the
line to dominate at the moment of crossing. The smoothed foot point already
gives a usable velocity.

**Done when.** Evaluated with 1.4, with the false-positive count before/after.

## [ ] 4.3 Ground-plane homography — half a day plus a tape measure

**Why.** The line test is in image space, so the same physical step means a
different number of pixels near and far. A homography makes `min_travel_px` a
real distance (0.4 m), makes walking speed available as a feature, and makes the
geometry transferable to a second camera without re-tuning.

**How.** Measure four points on the shop floor, solve with
`cv2.findHomography`, store in `configs/default.yaml` under `door:`, and run the
crossing test in metres.

**Done when.** `min_travel_px` is replaced by `min_travel_metres` and 1.4 shows
no regression.

## [ ] 4.4 Entry/exit reconciliation as a health metric — 2 h

**Why.** Every entry should eventually be matched by an exit. The ratio is the
**earliest warning that tracking has degraded** — new lighting, a moved camera, a
dirty lens — long before anyone notices the counts are wrong.

**How.** `GET /api/v1/counts` already returns `unmatched_exits`. Add the
symmetric `unmatched_entries` and a rolling 24 h ratio, and log a warning when it
crosses a threshold set from a known-good day.

**Done when.** A bad day is visibly distinguishable from a good day in the API
response alone.

---

# Phase 5 — Run it unattended

## [x] 5.1 Refloor CRM integration — done, needs the token and the codes

**Done.** The CRM contract is implemented against
<https://crm.refloor-nsk.ru/pub/docs/cam/>: multipart POST with Bearer auth,
`tt`/`camera`/`role`/`time`/`probability`/`event` plus `photo` and `crop` as file
uploads, disk spool with replay, and `scripts/mock_crm.py` for testing without
touching production. See [CRM.md](CRM.md). Verified end to end against the mock:
a real crossing produced `CRM ok id=2 role=guest event=detect` with both images.

## [ ] 5.1a Fill in the token and the CRM codes — 15 min, blocking

**Why.** Nothing sends until these three are set, and a wrong `camera` code
produces cards that silently land against the wrong camera.

**How.**
1. Get the token from the portal (`/local/camera_cards/config.php`) and put it in
   `.env` as `RA_CRM_TOKEN=...`.
2. Ask whoever runs the CRM for the real `tt` (trade point) and `camera` codes,
   and set `crm.tt` / `crm.camera_code` in `configs/default.yaml`.
3. Confirm before going near production:
   ```bash
   python scripts/test_crm.py --dry-run
   ```

**Done when.** `python scripts/test_crm.py --send` returns `sent=1 failed=0` and
the card is visible in the CRM.

## [ ] 5.1b Confirm the event and role codes with the CRM side — 30 min

**Why.** `role` is a strict enum (`employee`/`guest`) and that mapping is
unambiguous. **`event` is a free-text string**, and the defaults
(`entry` → `detect`, `exit` → `left`) were taken from the examples in the API
doc, not from anyone who owns the CRM. If they expect different codes, every card
so far is filed under the wrong event.

**How.** Confirm, then adjust if needed:
```yaml
crm:
  event_map: {entry: detect, exit: left}
```

**Done when.** The codes are confirmed by the CRM owner, and this line is updated
with what they said.

## [ ] 5.1c Decide the unmatched-exit policy with the CRM owner — 15 min

**Why.** `skip_unmatched_exits: true` currently drops exits from tracks that were
never seen entering. Those are usually tracking artefacts, and they were the
dominant failure of the old pipeline — but the CRM side may prefer to receive
everything and filter themselves.

**Done when.** The choice is made deliberately rather than inherited from the
default, and noted here.

## [ ] 5.1d Watch the first live day — 1 h spread over a day

**Why.** The first day is when a wrong code, a rejected field or a certificate
problem shows up, and it is much cheaper to catch then.

**How.** After going live, check periodically:
```bash
dir runs\live\crm_spool          # should be empty
findstr /C:"CRM" runs\live\logs\live.log
```
The end-of-run summary line is `CRM sink: sent=N failed=N spooled=N skipped=N`.

**Done when.** A full trading day ends with `failed=0` and an empty spool, and
the card count in the CRM matches the entry count in `entrance_events.csv`.

> Note: the API has no idempotency key, so a POST that succeeds but whose
> response is lost will duplicate a card on retry. If duplicates turn up, ask the
> CRM side to dedup on `(tt, camera, time)`.

## [ ] 5.2 Run as a Windows service — half a day

**Why.** The pipeline is started by hand. It needs to survive a reboot and
restart itself after a crash.

**How.** NSSM or a Scheduled Task with `runtime.duration_seconds: 0`. Restarts
are already safe — the spool preserves undelivered events and the CSV/JSONL
sinks append.

**Done when.** It survives a reboot and a `taskkill` without losing events, and
the API is up on boot.

## [ ] 5.3 Storage budget and retention — 2 h

**Why.** Measured on this footage at 1280x720: mp4v ≈ **3.0 GB per recorded
hour** (MJPG was 22.9, which is why the default changed). Recording is
occupancy-gated, so the real figure is 3.0 GB × hours-with-customers-present. A
busy shop can be occupied most of the day.

Two things worth knowing before setting this up:
- `cv2.VIDEOWRITER_PROP_QUALITY` is **ignored** by OpenCV 4.14's FFmpeg backend —
  `recording.quality` currently does nothing for video. To actually reduce size,
  lower `recording.width` or change the codec.
- Snapshot JPEG quality *does* work (it goes through `IMWRITE_JPEG_QUALITY`).

**How.** Decide a retention window, then a scheduled job that deletes
`runs/live/sessions/<date>/` and `snapshots/<date>/` older than it. Check the
retention against whatever rules apply to recording customers on the premises.

**Done when.** Disk use is bounded and the bound is written down.

## [ ] 5.4 Expose health metrics — 1 h

**Why.** Diagnosing a remote box currently means reading log files.

**How.** `pipeline/runner.py::_tick` already computes AI FPS, dropped frames,
queue depths, reconnect count and stitch count. Expose them as
`GET /api/v1/health/metrics`.

**Done when.** One HTTP call answers "is it healthy right now".

---

# Phase 6 — Optional, once the above is stable

Do **not** start these before Phase 2. A faster pipeline producing wrong events
is not an improvement.

## [ ] 6.1 TensorRT FP16 engine — 1 h, 2–3× detector throughput
Port the old `inference/export_yolo_l_trt.py` to `scripts/export_engine.py`. Use
a static batch — the dynamic profile exceeded the 12 GB card before.

## [ ] 6.2 Try a smaller detector — 2 h
`yolo26x-seg` is 142 MB and likely overkill for a fixed doorway. Compare
`yolo26m-seg` and `yolo26l-seg` on **your** crops, not COCO mAP. 1.5–2× if it
holds up.

## [ ] 6.3 `retina_masks: false` — 30 min
~10–15%. Masks get coarser, so re-check that `classifier.min_mask_fill` still
passes good crops.

## [ ] 6.4 SQLite instead of JSONL — half a day
`api/store.py` re-reads whole files per request. Fine at hundreds of events a
day, wrong at tens of thousands. `JsonlStore` is the only thing that knows the
format — a `SqliteStore` with the same five methods is a drop-in. Do this when
the API gets a real consumer.

## [ ] 6.5 Cross-camera identity — several days
Share the ReID gallery between cam1 and cam2 so someone leaving cam1's view is
re-identified in cam2. Fixes occupancy in a larger shop and gives dwell time per
zone. Natural extension of `models/stitcher.py`: same three gates, keyed on a
shared gallery.

## [ ] 6.6 Multi-camera deployment — 2 h
Split `configs/default.yaml` into `configs/cam1.yaml` / `cam2.yaml` and run one
process per camera (`--config` already supports it). One process each keeps a GPU
stall on one stream from affecting the other.

---

# Deliberately not on this list

* **Training a bespoke person detector.** The COCO-pretrained YOLO is not the
  bottleneck; identity and event logic are.
* **A larger classifier backbone.** With ~4k crops from ~9 capture sessions, more
  capacity buys more overfitting. Fix the data (3.1) first.
* **Pose estimation for crossing detection.** A real improvement over 4.1, but
  several times the GPU cost for a doorway a mask foot point handles.
