#!/usr/bin/env python3
"""Live entrance analytics.

    python scripts/run_live.py --test-mode              # collect, send nothing
    python scripts/run_live.py --crm                    # collect AND send
    python scripts/run_live.py --source clip.avi        # replay a recording instead
    python scripts/run_live.py --record occupancy       # only record while customers inside
    python scripts/run_live.py --crm --hours 10-21       # only run 10:00-21:00, GPU freed the rest of the day

With --hours, the process itself waits (no camera connection, no models
loaded, no GPU touched) until the window opens, runs normally inside it, and
exits cleanly the instant the window closes so the GPU is fully released. Under
the supervised deployment (deploy/run_service.bat) the outer loop relaunches it
15s later, and it goes straight back to waiting -- one relaunch a day, not one
every 15 seconds all night.

TEST MODE collects everything the CRM would have received into
``<output>/crm_outbox/`` -- the exact multipart fields as JSON plus the two
JPEGs -- and sends nothing. Video recording is turned off, because that is the
only thing here that costs gigabytes. Open ``crm_outbox/index.html`` to see what
was collected.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retail_analytics.config import load_config
from retail_analytics.logging_setup import setup
from retail_analytics.pipeline.runner import RealtimeRunner
from retail_analytics.pipeline.source import open_source
from retail_analytics.schedule import Window, parse_hours, write_waiting_heartbeat
from retail_analytics.sinks import (ApiSink, CameraCardsSink, CsvSink, JsonlSink,
                                    SinkGroup)
from retail_analytics.types import local_now

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--source", default="", help="Video file to replay instead of the camera")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--skip-frames", type=int, default=0,
                        help="Decode and discard N frames (use for damaged AVIs that seek badly)")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--record", choices=("off", "continuous", "occupancy", "both"), default=None,
                        help="Video recording. Test mode forces 'off' unless you pass this.")
    parser.add_argument("--snapshots", choices=("off", "full", "crop", "both"), default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--full-frame", action="store_true",
                        help="Detect on the whole frame instead of the door ROI "
                             "(only sensible once a fast small model is in use)")
    parser.add_argument("--duration", type=float, default=None, help="Stop after N seconds")
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--push-api", action="store_true", help="Enable the outbound API push")
    parser.add_argument("--push-url", default="", help="Override api.push_url (implies --push-api)")
    parser.add_argument("--test-mode", action="store_true",
                        help="Collect what would be sent into crm_outbox/ and send NOTHING. "
                             "Turns video recording off so nothing bulky is written.")
    parser.add_argument("--crm", action="store_true",
                        help="Send a camera card to the Refloor CRM on every crossing "
                             "(also collected into crm_outbox/)")
    parser.add_argument("--crm-dry-run", action="store_true",
                        help="Log the exact multipart payload instead of sending it")
    parser.add_argument("--crm-url", default="",
                        help="Override crm.base_url (e.g. http://127.0.0.1:877 for the mock)")
    parser.add_argument("--crm-tt", default="", help="Override crm.tt (trade point code)")
    parser.add_argument("--crm-camera", default="", help="Override crm.camera_code")
    parser.add_argument("--scramble-ids", type=int, default=0, metavar="N",
                        help="Robustness test: give every track a brand-new identity every "
                             "N frames. The in/out count should not change. 0 = off.")
    parser.add_argument("--hours", default="", metavar="HH-HH",
                        help="Only run inside this window, e.g. 10-21. Outside it the process "
                             "waits with no camera connection and no models loaded, then exits "
                             "cleanly the moment the window closes to free the GPU.")
    parser.add_argument("--log-level", default=None)
    return parser.parse_args()


def wait_for_operating_hours(config, output_dir: Path) -> None:
    """Block, touching neither the camera nor the GPU, until the window opens."""
    window = Window(config.runtime.operating_start_hour, config.runtime.operating_end_hour)
    tz = ZoneInfo(config.camera.timezone)
    now = local_now().astimezone(tz)
    if window.contains(now):
        return

    heartbeat_path = output_dir / config.output.heartbeat_file
    next_start = window.next_start(now)
    LOGGER.info("outside operating hours (%02d:00-%02d:00 %s); waiting until %s",
                config.runtime.operating_start_hour, config.runtime.operating_end_hour,
                config.camera.timezone, next_start.isoformat(timespec="seconds"))
    print(f"outside operating hours: next start at {next_start:%Y-%m-%d %H:%M} "
          f"({config.camera.timezone})")

    try:
        while True:
            now = local_now().astimezone(tz)
            remaining = window.seconds_until_open(now)
            if remaining <= 0:
                break
            write_waiting_heartbeat(heartbeat_path, next_start, config.runtime)
            time.sleep(min(remaining, 30.0))
    except KeyboardInterrupt:
        print("stopped while waiting for operating hours")
        raise SystemExit(0)
    LOGGER.info("operating hours reached: starting")


def build_config(args) -> "AppConfig":
    """Apply every CLI override to a freshly loaded config.

    Split out from main() so the override logic -- in particular, that a
    --source replay must disable operating hours entirely, not just skip the
    pre-flight wait -- can be tested without constructing a RealtimeRunner.
    """
    config = load_config(args.config)
    if args.record:
        config.recording.mode = args.record
    if args.snapshots:
        config.snapshots.mode = args.snapshots
    if args.imgsz:
        config.detector.imgsz = args.imgsz
    if args.full_frame:
        config.detector.full_frame = True
    if args.duration is not None:
        config.runtime.duration_seconds = args.duration
    if args.display:
        config.runtime.display = True
    if args.push_url:
        config.api.push_url = args.push_url
    if args.push_api or args.push_url:
        config.api.push_enabled = True
    if args.test_mode:
        config.crm.enabled = True
        config.crm.dry_run = True
        config.crm.outbox.enabled = True
        # Snapshots ARE the payload; without them a card is text only.
        if config.snapshots.mode == "off":
            config.snapshots.mode = "both"
        # Video is the only thing here measured in GB per hour. Test mode is
        # about seeing which events fire, not about keeping footage.
        if args.record is None:
            config.recording.mode = "off"
    if args.crm or args.crm_dry_run or args.crm_url:
        config.crm.enabled = True
    if args.crm_dry_run:
        config.crm.dry_run = True
    if args.crm_url:
        config.crm.base_url = args.crm_url
        # A local mock is plain http and needs no real token.
        config.crm.token = config.crm.token or "mock-token"
    if args.crm_tt:
        config.crm.tt = args.crm_tt
    if args.crm_camera:
        config.crm.camera_code = args.crm_camera
    if args.scramble_ids:
        config.runtime.id_scramble_frames = args.scramble_ids
    if args.hours:
        config.runtime.operating_start_hour, config.runtime.operating_end_hour = parse_hours(args.hours)
        config.runtime.operating_hours_enabled = True
    if args.log_level:
        config.runtime.log_level = args.log_level

    # Operating hours only gate the live camera: a --source replay is for
    # testing and offline analysis and must run whenever it is asked to,
    # regardless of the clock. Disabling the flag here (rather than only
    # skipping the pre-flight wait, below) also stops RealtimeRunner's own
    # in-loop check from cutting a replay short mid-file -- that check has no
    # idea whether the source is a camera or a file, only the config in front
    # of it.
    if args.source:
        config.runtime.operating_hours_enabled = False
    return config


def main() -> int:
    args = parse_args()
    config = build_config(args)

    output_dir = args.output_dir or config.output_root
    setup(config.runtime.log_level, output_dir / "logs", "live")

    if config.runtime.operating_hours_enabled:
        wait_for_operating_hours(config, output_dir)

    kwargs = {}
    if args.source:
        kwargs = {"start_frame": args.start_frame, "skip_frames": args.skip_frames,
                  "max_frames": args.max_frames or None}
    source = open_source(config, args.source or None, **kwargs)

    sink_list = [
        CsvSink(output_dir, config.output),
        JsonlSink(output_dir, config.output),
        ApiSink(config.api, output_dir),
    ]
    if config.crm.enabled:
        # Snapshots are what the CRM card carries; without them a card is text.
        if config.snapshots.mode == "off":
            print("warning: --crm with --snapshots off sends cards without images")
        sink_list.append(CameraCardsSink(config.crm, output_dir))
    sinks = SinkGroup(sink_list)

    if args.test_mode:
        outbox = output_dir / config.crm.outbox.dir
        print("\n" + "=" * 72)
        print("  TEST MODE - nothing will be sent to the CRM")
        print(f"  collecting into : {outbox}")
        print(f"  browse it at    : {outbox / 'index.html'}")
        print(f"  video recording : {config.recording.mode}"
              f"{'  (off, so nothing bulky is written)' if config.recording.mode == 'off' else ''}")
        print(f"  keeping         : {config.crm.outbox.max_days} days / "
              f"{config.crm.outbox.max_cards} cards / {config.crm.outbox.max_megabytes} MB")
        print("=" * 72 + "\n")
    RealtimeRunner(config, source, sinks, output_dir).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
