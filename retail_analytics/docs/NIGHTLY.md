# Recording, disk, and the nightly annotation routine

## Recording is on, bounded

`recording.mode: occupancy` (the default): one video file per visit, only
while a customer is inside. Not `continuous` -- an empty shop produces nothing
worth annotating, so recording it around the clock would only cost disk.

Bounded by two settings, enforced oldest-day-first, today never removed:

```yaml
recording:
  retention_max_days: 14
  retention_max_gigabytes: 100.0
```

Checked automatically every 30 minutes while the live pipeline runs
(`retention_check_seconds`), and on demand:

```bash
python scripts/prune_recordings.py
```

At ~3 GB per recorded hour, 100 GB is roughly a day of a genuinely busy shop
or several days of a normal one -- tune `retention_max_gigabytes` to what the
box can actually spare.

## The nightly routine

The live pipeline is normally idle overnight anyway if `--hours 10-21` is in
use -- the GPU is free. That is the natural time to turn the day's recordings
into material for the two labelling tools:

```bash
python scripts/nightly_batch.py
```

Does three things, none of which need a person watching:

1. **Prunes** old recordings (same as `prune_recordings.py`).
2. **Harvests classifier crops** from every recording under `sessions/` --
   reuses the exact quality gate the live classifier itself uses
   (`RoleTracker.assess`), so what lands here is the same population it would
   have scored, not an arbitrary sample. Goes to
   `data/rtsp_dataset_from_recordings/`, in the same `original/` + `masked/`
   shape `scripts/run_labeler.py` already reads.
3. **Harvests detector frames** from the same recordings, with the current
   detector's own (deliberately low-confidence) box suggestions attached --
   see `docs/ANNOTATE.md`. Goes to `data/annotate/`.

In the morning (or whenever), two independent things are waiting:

```bash
python scripts/run_labeler.py --source data/rtsp_dataset_from_recordings
# 1 / 2 / 3 / u  -- customer / staff / bad crop / undo

python scripts/run_annotator.py
# http://127.0.0.1:5050 -- correct detector boxes
```

Neither labelling step is automated -- that is a human judgement call by
design. Training is a separate, deliberate command once there is enough
freshly labelled data:

```bash
python scripts/train_classifier.py --dataset data/rtsp_dataset_from_recordings
python scripts/train_detector.py
```

### Running it as a scheduled task

`scripts/nightly_batch.py` can be wired into Task Scheduler the same way the
live pipeline is (see `docs/DEPLOY.md`, `deploy/install_task.ps1`) -- a second
task with a nightly trigger instead of "at startup", running
`python scripts\nightly_batch.py` in place of `run_service.bat`. Not installed
by default: harvesting is cheap but not free (it reruns the detector over
every frame it samples), so whether to fully automate it or just run it by
hand some evenings is a judgement call for how busy the box already is.

## Why crops, not faces

Classification stays on the whole-body/silhouette crop, not a face crop.
On an exit, most people are walking away from the camera -- no face is visible
at all, and an exit needs a role just as much as an entry does. A silhouette
also gives far more pixels to work with than a face ever would at doorway
distance, and it sidesteps the extra legal weight biometric (face) data
carries for a task that only needs "does this look like the uniform", not an
identity. If a face signal is ever added, it belongs as an optional third
channel *alongside* the body views (present on entry, a zero-vector when
absent), never as a replacement -- see `docs/ARCHITECTURE.md`.
