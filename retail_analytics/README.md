# Retail entrance analytics

One repository for the shop-camera pipeline that used to be a set of loose
scripts (`cam1.py`, `collect_dataset.py`, `label.py`, `online_labeler.py`,
`train.py`, `inference/inference.py`, `inference/retail_realtime.py`).

It connects to an RTSP camera, detects and tracks people at the door, decides
who is **staff** and who is a **customer**, records **entries and exits** across
a door line, **records video only while customers are in the shop**, runs an
**offline segmentation pass** over those recordings, and **pushes everything out
over an API**.

```
RTSP ──► detect (door ROI) ──► track + ReID ──► stitch global ids
                                                      │
                        ┌─────────────────────────────┤
                        ▼                             ▼
              staff/customer roles            line-crossing state machine
                        │                             │
                        └──────────► occupancy ◄──────┘
                                        │
             ┌──────────────┬───────────┼───────────────┬──────────────┐
             ▼              ▼           ▼               ▼              ▼
       visit recording   snapshots   CSV / JSONL     API push      live preview
             │
             └──► offline segmentation pass (full-frame, per-person tracks)
```

## Install

```bash
python -m pip install -r requirements.txt
```

Then put the three weight files in `models/` (see [models/README.md](models/README.md))
and copy `.env.example` to `.env` with your camera credentials.

## Run

```bash
python scripts/run_live.py
```

| command | what it does |
|---|---|
| `scripts/run_live.py` | live analytics: events, snapshots, occupancy-gated recording |
| `scripts/run_live.py --source clip.avi` | replay a recording through the same pipeline |
| `scripts/run_offline.py --sessions` | full-frame segmentation over every visit recording |
| `scripts/run_api.py` | serve the read API on `127.0.0.1:8080` |
| `scripts/run_live.py --test-mode` | **collect every CRM card into `crm_outbox/`, send nothing** |
| `scripts/run_live.py --crm` | same, but also send them |
| `scripts/show_outbox.py` | what was collected, and where the disk went |
| `scripts/verify_counting.py` | replay a clip with identity deliberately destroyed; counts must match |
| `scripts/harvest_frames.py` | sample frames from a recording, with the current detector's own boxes attached |
| `scripts/run_annotator.py` | browser box-editor for correcting/confirming those boxes — [docs/ANNOTATE.md](docs/ANNOTATE.md) |
| `scripts/export_annotations.py` | assemble reviewed frames into an Ultralytics dataset (leak-free split) |
| `scripts/train_detector.py` | fine-tune a small YOLO on it |
| `scripts/nightly_batch.py` | prune old recordings + harvest fresh material for both labellers, in one command |
| `scripts/harvest_classifier_crops.py` | pull quality-gated customer/staff crops from a recording |
| `scripts/prune_recordings.py` | enforce the recording disk cap right now |
| `scripts/test_crm.py --dry-run` | show one payload without running the camera |
| `scripts/mock_crm.py` | a local stand-in for the CRM, with a browser view of received cards |
| `scripts/calibrate_door.py` | click A, B and an inside point to set the door line |
| `scripts/collect_dataset.py` | collect person crops for labelling |
| `scripts/run_labeler.py` | browser labeller: `1` customer, `2` staff, `3` bad crop, `u` undo |
| `scripts/train_classifier.py` | train the staff/customer classifier |

Everything is configured in [`configs/default.yaml`](configs/default.yaml); the
flags above only override the common fields.

## Output

```
runs/live/
├── heartbeat.json                 liveness for the watchdog, every 30 s
├── entrance_events.csv / .jsonl   one row per crossing
├── visit_sessions.csv / .jsonl    one row per "customers were in the shop" stretch
├── track_summary.csv              periodic per-track state
├── occupancy.jsonl                who is inside, every 5 s
├── snapshots/20260827/            JPEGs of each crossing (full frame + person crop)
├── sessions/20260827/             visit recordings (only if recording is on)
├── crm_outbox/                    what the CRM was given: fields + both JPEGs
├── crm_spool/                     cards that could not be delivered yet
└── preview_latest.jpg             live preview
```

## Refloor CRM

Crossings can be pushed to the CRM as camera cards
(<https://crm.refloor-nsk.ru/pub/docs/cam/>): multipart POST with a Bearer token,
carrying role, time, probability and both JPEGs.

```bash
python scripts/run_live.py --test-mode     # collect into crm_outbox/, send NOTHING
python scripts/show_outbox.py --list       # see what was collected
python scripts/run_live.py --crm           # collect AND send
```

**Test mode** writes every card the CRM would have received to
`runs/live/crm_outbox/` — the exact multipart fields as JSON plus both JPEGs —
and sends nothing. Open `crm_outbox/index.html` to page through them. Video
recording is off in test mode, the images are hard-linked rather than copied,
and retention caps the folder by age, count and size, so it cannot fill the disk.

Live mode writes the same record *and* sends. Cards that cannot be delivered
spool to disk and replay automatically. Full guide: [docs/CRM.md](docs/CRM.md).

## API

`scripts/run_api.py` serves the read side:

```
GET  /health
GET  /api/v1/occupancy                    who is inside right now
GET  /api/v1/events?since=&limit=&event=&role=
GET  /api/v1/counts?since=                entries / exits / unique visitors
GET  /api/v1/sessions?limit=
GET  /api/v1/sessions/<id>/video
GET  /api/v1/snapshots/<path>
POST /api/v1/events                       ingest (mirror of the push payload)
```

The push side is `retail_analytics/sinks/api_sink.py`. It batches events on a
background thread, retries with backoff, and **spools failures to disk** so a
network outage does not lose a day of events. It is a stub in one respect only:
`push_url` and the payload schema are placeholders. Set `api.push_enabled: true`
and point `push_url` at the real endpoint; replace `ApiSink._post` if the
transport is not HTTP.

```json
{"schema": "retail-analytics/v1", "site_id": "shop-001",
 "kind": "entrance_event", "sent_at": "...", "data": { ... }}
```

## Documentation

| file | what it is |
|---|---|
| [docs/TODO.md](docs/TODO.md) | **start here** — the concrete work list, in order, with acceptance criteria |
| [docs/CRM.md](docs/CRM.md) | sending crossings to the Refloor CRM as camera cards: token, testing, troubleshooting |
| [docs/ANNOTATE.md](docs/ANNOTATE.md) | hand-label your own footage and fine-tune a small, fast detector |
| [docs/NIGHTLY.md](docs/NIGHTLY.md) | bounded recording + the nightly routine that keeps both labellers fed |
| [docs/DEPLOY.md](docs/DEPLOY.md) | running it permanently: starts at boot, survives logout, restarts itself |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | how the pipeline fits together and why the old one was inaccurate |
| [docs/IMPROVEMENTS.md](docs/IMPROVEMENTS.md) | the menu of possible improvements, ranked by value per hour |
| [docs/MIGRATION.md](docs/MIGRATION.md) | where each old script went, and what behaviour changed |

## What changed, and why

The old pipeline logged mostly wrong events. Three root causes, all fixed here —
the reasoning is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

1. **Events fired on a single-frame sign flip** of one raw bbox foot point. Any
   jitter produced an event, which is why the old `entrance_events.csv` is
   dominated by `exit / passerby` rows for people who never existed. Replaced by
   a debounced state machine with hysteresis, a minimum track age and a travel
   gate (`pipeline/crossing.py`).
2. **The tracker created a new ID from any 0.08-confidence blob**, so three hours
   of footage produced ~3900 track IDs. `new_track_thresh` is now 0.55 while weak
   detections may still *extend* a track, and a stitcher re-attaches tracks that
   die and reappear (`models/stitcher.py`). Counting no longer depends on any of
   that working: crossing state is handed over between ids, and occupancy is
   entries minus exits rather than a set of ids.
3. **The classifier was evaluated on a random split of crops taken from
   consecutive video frames**, so the same person was in train and test. It
   reported 96.9% accuracy and then scored real staff at `p_staff ≈ 0.002` in
   production. The split is now by capture session (`training/data.py`).

## Tests

```bash
python -m pytest tests -q
```

The crossing, occupancy, role-gating, recording, API-sink and split tests need
no GPU and no model weights.

## Next steps

Two things are worth doing before trusting any number this produces:
**rotate the camera password** (the old `cam1.py` had it as a literal) and
**retrain the classifier** on the leak-free split. Both are written up as
[docs/TODO.md](docs/TODO.md) items 0.1 and 1.1.
