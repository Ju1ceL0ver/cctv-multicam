# Where the old code went

| old file | new home | notes |
|---|---|---|
| `inference/retail_realtime.py` | `pipeline/runner.py` + `pipeline/crossing.py` + `pipeline/roles.py` + `recording/` + `snapshots.py` | split by responsibility; the crossing logic is rewritten |
| `inference/inference.py` | `models/detector.py`, `models/tracker.py`, `models/classifier.py`, `offline/segment_video.py` | constants moved into `configs/default.yaml` |
| `cam1.py` | `dataset/rtsp_collector.py` + `config.py` | credentials moved to `.env`; crop quality gating added |
| `collect_dataset.py` | `dataset/rtsp_collector.py` | the two collectors did nearly the same job; merged |
| `online_labeler.py` | `dataset/labeler.py` | condensed; `__dup_NNN` masks are now usable by training |
| `label.py` (Tkinter) | dropped | the browser labeller supersedes it and works over the tunnel |
| `train.py` | `training/train.py` + `training/data.py` | **the split changed** — see below |
| `inference/batch_benchmark.py`, `benchmark_compiled_models.py`, `compiled_batches.py`, `export_yolo_l_trt.py`, `inspect_osnet_backend.py` | not ported | one-off benchmarking; results are summarised in `IMPROVEMENTS.md` Tier 3 |
| `inference/retail_live/recordings/structural_v8_segment_query.py` | not ported | this is a **floor-plan** decoder from the `plan_parsing` project that ended up in the CCTV recordings folder by accident — it has nothing to do with CCTV |
| `Untitled*.ipynb` | not ported | scratch notebooks |

## Behaviour changes you will notice

**Far fewer events, and they are the right ones.** The old
`entrance_events.csv` logged an event on any single-frame sign flip. If you
compare counts before and after, the new number will be much lower — that is the
fix, not a regression. `unmatched` marks an exit from a track that was never seen
entering.

**Track IDs are stable and start from 1.** Events carry both `track_id` (the raw
tracker id) and `global_id` (stable across stitching). Use `global_id` for
counting; `track_id` is for debugging.

**CSV columns changed.** The event row grew from 12 to 26 columns. The old code
would have appended new-order rows under the old header, shifting every value;
`ensure_header` now rotates a mismatched file to
`entrance_events.<timestamp>.old.csv` instead.

**Recording is occupancy-gated by default.** `recording.mode: occupancy` writes
one file per visit, into `runs/live/sessions/<date>/`, with a pre-roll. Set
`mode: continuous` for the old always-on segmented behaviour, or `both`.

**`staff_probability` will read differently after retraining.** The current
`best_model.pt` was selected on a leaked split. It loads and runs fine, but see
`IMPROVEMENTS.md` 1.1 before trusting its numbers.

## Reusing the existing data

The old directories map onto the new layout without moving anything:

```yaml
# configs/default.yaml
models_root: C:\Users\ArykovAA\cctv_ai\inference\models
classifier:
  weights: C:\Users\ArykovAA\cctv_ai\training_output_dual_resnet18\best_model.pt
```

or copy the three weight files into `models/`. For training, point `--dataset`
at the existing labelled set:

```bash
python scripts/train_classifier.py --dataset C:\Users\ArykovAA\cctv_ai\demo_cctv
```

`training/data.py` reads both filename conventions already present there
(`cam1_2026-06-23_12-49-18__vhash_...` from video crops and
`cam1__ts_2026-08-02T...` from RTSP snapshots) and also pairs the `__dup_NNN`
masks that the old `train.py` silently discarded — 693 of them in `demo_cctv`.
