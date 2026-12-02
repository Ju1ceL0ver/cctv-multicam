# Hand-annotate, then train a small detector

Right now detection sometimes confuses or misses people, and classification is
weak too (the classifier is being rewritten separately -- this page is only
about the **detector**). The fix here is not a threshold tweak: hand-label
frames from your own footage, fine-tune a small YOLO on them, and eventually
run that small model on full frames instead of just the door crop.

```
harvest frames  →  annotate in the browser  →  export dataset  →  train small model  →  swap it in
(scripts/         (scripts/                    (scripts/           (scripts/            (configs/
 harvest_frames)   run_annotator)               export_annotations)  train_detector)      default.yaml)
```

## 1. Harvest frames

```bash
python scripts/harvest_frames.py --video path\to\recording.avi
```

Samples ~1 frame/second (`--every 25` at 25 fps), skips motion-blurred frames,
and runs the **current** detector on each one so its own boxes come along as a
starting point. Low confidence on purpose (`--confidence 0.10`, well below the
live pipeline's 0.25): a box the model is unsure about is exactly the kind of
example worth a human's judgement.

```bash
python scripts/harvest_frames.py --video clip.avi --every 10 --confidence 0.05
```

Run it against a few different recordings (different times of day, different
crowd levels) -- each becomes its own group under
`data/annotate/images/<video>_<date>/`, which matters for the leak-free split
in step 3.

## 2. Annotate

```bash
python scripts/run_annotator.py
```

Open **http://127.0.0.1:5050** in a browser on the same machine.

Every frame opens showing the detector's own suggested boxes -- dashed amber,
meaning "unconfirmed". The job is almost always *correcting*, not drawing from
scratch:

| action | how |
|---|---|
| move a box | drag its body |
| resize a box | drag a corner handle |
| delete a false positive | select it, press `Delete` |
| draw a missed person | drag on empty canvas |
| confirm and move on | `S` (save & next) |
| confirm "nobody in this frame" | `0` |
| jump to the next unreviewed frame | `U` |
| step through everything (reviewed or not) | `←` `→` |

A frame the detector already gets right needs one keystroke (`S`). A frame it
garbles is the one worth spending time on -- which is also exactly the
training signal a fine-tune needs most.

Saving writes a standard YOLO `.txt` label next to the image. An **empty**
save is a real, confirmed answer ("no people here"), not a skip -- Ultralytics
needs negative examples too, and this is how the tool tells "reviewed and
empty" apart from "not looked at yet".

Progress is tracked by the presence of that label file, so closing the
browser and coming back later resumes exactly where you left off (via `U`).

## 3. Export

```bash
python scripts/export_annotations.py
```

Assembles everything that has been **saved** (not just harvested -- an
unreviewed suggestion never counts as ground truth) into
`data/detector_dataset/`, in the layout Ultralytics expects
(`images/train`, `images/val`, `labels/train`, `labels/val`, `data.yaml`).

The train/val split is **by harvested group**, not by frame -- the same
principle as the classifier's split (`training/data.py`): consecutive frames
from one clip are near-duplicates, so splitting at the frame level would put
the same moment on both sides and inflate the validation score. With only one
group so far, it warns and reuses it for both, which is honest but not
trustworthy -- harvest at least two separate recordings before trusting a
validation number.

## 4. Train

```bash
python scripts/train_detector.py
```

Fine-tunes a **nano** YOLO checkpoint (`yolo26n.pt` by default -- override with
`--base-model yolo11n.pt` or any other Ultralytics name if that one isn't
available) on the exported dataset. Ultralytics does the actual training loop;
this only sets CCTV-appropriate defaults: brightness jitter for day vs.
artificial light, a few degrees of rotation tolerance (a mounted camera is
never perfectly level), scale augmentation for people near vs. far from the
lens.

```bash
python scripts/train_detector.py --epochs 150 --imgsz 960
```

Watch the val mAP Ultralytics prints each epoch. The result lands at
`runs/detector_train/cctv_nano/weights/best.pt`.

## 5. Swap it in

```yaml
# configs/default.yaml
detector:
  weights: runs/detector_train/cctv_nano/weights/best.pt
  task: detect          # a nano checkpoint fine-tuned this way has no masks
```

**About masks.** The fine-tuned model is a plain detector, not a segmenter --
hand-annotating polygons is far slower than boxes, and boxes are what fixes
"sometimes wrong detection". Everything downstream that used to consume masks
(the classifier's foreground weighting, the overlay, the mask-fill quality
gate) still gets one: `PersonDetector` fills a **box-shaped** mask instead of
failing or going empty. It is coarser than a real segmentation mask, but never
wrong in the way an all-empty fallback would be (which would make the quality
gate reject every crop). You will likely want to loosen
`classifier.min_mask_fill` since a box-shaped mask has no reason to fail it,
and this is exactly the kind of thing you said you'd handle when you rewrite
the classifier.

**Full frames.** Once the small model is fast enough to be worth it:

```bash
python scripts/run_live.py --crm --full-frame
```

or `detector.full_frame: true` in the config. This removes the door-ROI crop
entirely -- the whole shop is seen, not just the doorway -- which the big
model could never afford. Measure the achieved AI fps first
(`heartbeat.json` / the periodic log line); if it drops enough to widen
`min_visible_seconds` past a second or so, back off `imgsz` before touching
anything else (see `ARCHITECTURE.md`, "Counting is the core").

## Iterating

This loop is meant to run more than once. Compare the fine-tuned model against
the current one on a fixed held-out clip before replacing it:

```bash
python scripts/run_offline.py --video held_out_clip.avi --door-roi
```

with each `detector.weights` in turn, and look at the produced
`_tracks.json` / annotated video side by side. Harvest more from whatever it
still gets wrong, annotate, re-export, re-train.
