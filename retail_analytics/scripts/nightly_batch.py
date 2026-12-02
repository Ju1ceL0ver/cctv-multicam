#!/usr/bin/env python3
"""One command for the nightly routine: prune old recordings, then pull fresh
material for both labelling tools out of today's (or recent) footage.

    python scripts/nightly_batch.py

Meant to run in the operating-hours gap (the GPU is free then if --hours is
in use), either by hand or as a second scheduled task alongside
deploy/install_task.ps1. It does NOT label or train anything itself -- both
of those need a human's judgement (the browser tools) or a deliberate command
(train_classifier.py / train_detector.py) -- this just makes sure there is
always something fresh waiting when you sit down to it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retail_analytics.config import load_config
from retail_analytics.dataset.harvest_crops import harvest_directory
from retail_analytics.logging_setup import setup
from retail_analytics.recording.retention import prune_recordings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Where the live pipeline writes -- default: output.root")
    parser.add_argument("--annotate-root", type=Path, default=None,
                        help="Default: data/annotate (detector box-annotation)")
    parser.add_argument("--crops-root", type=Path, default=None,
                        help="Default: data/rtsp_dataset_from_recordings (classifier crops)")
    parser.add_argument("--max-seconds-per-video", type=float, default=0.0,
                        help="Cap classifier-crop harvesting time per recording (step 2 only); "
                             "0 = the whole file. Detector frame harvesting always samples the "
                             "whole recording at its own --every interval.")
    parser.add_argument("--skip-crops", action="store_true")
    parser.add_argument("--skip-frames", action="store_true",
                        help="Skip detector frame harvesting (only pull classifier crops)")
    args = parser.parse_args()

    setup("INFO", None, "nightly_batch")
    config = load_config(args.config)
    output_dir = args.output_dir or config.output_root
    sessions_dir = output_dir / "sessions"

    print("=" * 72)
    print("1/3  pruning old recordings")
    print("=" * 72)
    pruned = prune_recordings(output_dir, config.recording)
    print(json.dumps(pruned, indent=2) if pruned else "retention disabled")

    crop_summary = []
    if not args.skip_crops:
        print("\n" + "=" * 72)
        print("2/3  harvesting classifier crops (customer/staff labeller)")
        print("=" * 72)
        crops_root = args.crops_root or config.resolve("data/rtsp_dataset_from_recordings")
        crop_summary = harvest_directory(config, sessions_dir, crops_root, config.camera.name,
                                         max_seconds=args.max_seconds_per_video)
        total_crops = sum(r["crops_saved"] for r in crop_summary)
        print(f"{total_crops} crop(s) across {len(crop_summary)} recording(s) -> {crops_root}")

    frame_summary = []
    if not args.skip_frames:
        print("\n" + "=" * 72)
        print("3/3  harvesting detector frames (box annotator)")
        print("=" * 72)
        from retail_analytics.annotate.harvest import default_group, harvest_video
        annotate_root = args.annotate_root or config.resolve("data/annotate")
        videos = sorted(p for p in sessions_dir.rglob("*")
                        if p.suffix.lower() in (".mp4", ".avi", ".mkv"))
        for video in videos:
            group = default_group(video)
            try:
                frame_summary.append(harvest_video(config, video, annotate_root, group))
            except Exception as error:
                print(f"  skipped {video.name}: {error}")
        total_frames = sum(r["frames_saved"] for r in frame_summary)
        print(f"{total_frames} frame(s) across {len(frame_summary)} recording(s) -> {annotate_root}")

    print("\n" + "=" * 72)
    print("done -- when you're ready:")
    if crop_summary:
        print("  python scripts/run_labeler.py --source "
              f"{args.crops_root or config.resolve('data/rtsp_dataset_from_recordings')}")
    if frame_summary:
        print("  python scripts/run_annotator.py")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
