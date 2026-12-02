#!/usr/bin/env python3
"""Check the CRM connection without running the camera.

Three things it can do:

    # 1. Show exactly what would be sent, send nothing:
    python scripts/test_crm.py --dry-run

    # 2. Send one real test card (uses a snapshot from a previous run if there
    #    is one, otherwise generates a placeholder image):
    python scripts/test_crm.py --send

    # 3. Replay real crossings from a finished run, so the CRM gets cards that
    #    look exactly like production ones:
    python scripts/test_crm.py --replay runs/live --limit 5

Add --url http://127.0.0.1:8770 to aim any of them at scripts/mock_crm.py
instead of production.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retail_analytics.config import load_config
from retail_analytics.logging_setup import setup
from retail_analytics.sinks.crm_sink import CameraCardsSink, Card, card_from_event
from retail_analytics.types import CrossingEvent


def placeholder_image(path: Path, text: str) -> Path:
    import cv2
    import numpy as np
    image = np.full((360, 640, 3), 40, np.uint8)
    cv2.putText(image, "RETAIL ANALYTICS TEST CARD", (28, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 210, 255), 2, cv2.LINE_AA)
    cv2.putText(image, text, (28, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (230, 230, 230), 2, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return path


def newest_snapshots(output_dir: Path) -> tuple[str, str]:
    """Reuse a real crossing snapshot if a previous run left one behind."""
    snapshots = sorted((output_dir / "snapshots").rglob("*_full.jpg"))
    if not snapshots:
        return "", ""
    full = snapshots[-1]
    crop = full.with_name(full.name.replace("_full.jpg", "_crop.jpg"))
    return str(full), (str(crop) if crop.is_file() else "")


def make_test_event(config, output_dir: Path, role: str, event: str) -> CrossingEvent:
    full, crop = newest_snapshots(output_dir)
    if not full:
        scratch = output_dir / "crm_test"
        full = str(placeholder_image(scratch / "test_full.jpg",
                                     f"{event} / {role} / {datetime.now():%Y-%m-%d %H:%M:%S}"))
        crop = str(placeholder_image(scratch / "test_crop.jpg", role))
    return CrossingEvent(
        track_id=999, global_id=999, event=event, role=role,
        staff_probability=0.93 if role == "staff" else 0.04,
        detection_confidence=0.95, box=(100, 100, 300, 600), foot=(200, 600),
        frame_index=0, classifier_samples=8, role_locked=True,
        site_id=config.api.site_id, camera=config.camera.name,
        camera_ip=config.camera.ip, snapshot_full=full, snapshot_crop=crop)


def events_from_run(output_dir: Path, limit: int) -> list[CrossingEvent]:
    path = output_dir / "entrance_events.jsonl"
    if not path.is_file():
        raise SystemExit(f"No events found at {path}. Run the pipeline first.")
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    events = []
    for row in rows[-limit:]:
        events.append(CrossingEvent(
            track_id=int(row.get("track_id", 0)), global_id=row.get("global_id"),
            event=row.get("event", "entry"), role=row.get("role", "customer"),
            staff_probability=float(row.get("staff_probability", 0.0)),
            detection_confidence=float(row.get("detection_confidence", 0.0)),
            box=(row.get("box_x1", 0), row.get("box_y1", 0),
                 row.get("box_x2", 0), row.get("box_y2", 0)),
            foot=(row.get("foot_x", 0), row.get("foot_y", 0)),
            frame_index=int(row.get("frame_index", 0)),
            classifier_samples=int(row.get("classifier_samples", 0)),
            role_locked=bool(row.get("role_locked")), unmatched=bool(row.get("unmatched")),
            event_id=row.get("event_id", ""),
            moment=datetime.fromisoformat(row["time_local"]) if row.get("time_local")
            else datetime.now().astimezone(),
            site_id=row.get("site_id", ""), camera=row.get("camera", ""),
            camera_ip=row.get("camera_ip", ""),
            snapshot_full=row.get("snapshot_full", ""),
            snapshot_crop=row.get("snapshot_crop", "")))
    return events


def report(config, events: list[CrossingEvent]) -> None:
    print(f"\nendpoint : {config.crm.base_url.rstrip('/')}{config.crm.add_path}")
    token = config.crm.token
    print(f"token    : {'set (' + token[:4] + '...' + token[-4:] + ')' if len(token) > 8 else ('set' if token else 'NOT SET')}"
          f"   [{config.crm.token_env} or crm.token]")
    print(f"tt       : {config.crm.tt}\ncamera   : {config.crm.camera_code}")
    print(f"filters  : entry={config.crm.send_entry} exit={config.crm.send_exit} "
          f"skip_unmatched_exits={config.crm.skip_unmatched_exits} roles={list(config.crm.send_roles)}")
    print(f"\n{len(events)} event(s) to consider:")
    for event in events:
        card = card_from_event(event, config.crm)
        if card is None:
            print(f"  SKIP  {event.event:<5} role={event.role:<9} "
                  f"unmatched={event.unmatched}  (filtered by config)")
            continue
        print(f"  SEND  " + "  ".join(f"{k}={v}" for k, v in card.fields.items()))
        for name, path in (("photo", card.photo), ("crop", card.crop)):
            mark = "ok " if path and Path(path).is_file() else "MISSING" if path else "-"
            print(f"          {name:<5} {mark:<7} {path or ''}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--url", default="", help="Override crm.base_url")
    parser.add_argument("--token", default="", help="Override the token for this run only")
    parser.add_argument("--tt", default="")
    parser.add_argument("--camera-code", default="")
    parser.add_argument("--role", choices=("staff", "customer"), default="customer")
    parser.add_argument("--event", choices=("entry", "exit"), default="entry")
    parser.add_argument("--dry-run", action="store_true", help="Show the payload, send nothing")
    parser.add_argument("--send", action="store_true", help="Actually send one test card")
    parser.add_argument("--replay", type=Path, default=None,
                        help="Send cards for real events from a finished run directory")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    config = load_config(args.config)
    config.crm.enabled = True
    if args.url:
        config.crm.base_url = args.url
        config.crm.token = config.crm.token or "mock-token"
    if args.token:
        config.crm.token = args.token
    if args.tt:
        config.crm.tt = args.tt
    if args.camera_code:
        config.crm.camera_code = args.camera_code
    config.crm.dry_run = args.dry_run or not (args.send or args.replay)
    setup("INFO")

    output_dir = args.output_dir or args.replay or config.output_root
    events = (events_from_run(args.replay, args.limit) if args.replay
              else [make_test_event(config, output_dir, args.role, args.event)])
    report(config, events)

    if config.crm.dry_run:
        print("\ndry run: nothing was sent. Add --send (or --replay DIR) to send for real.")
    if not config.crm.token:
        print(f"\nNo token. Put it in .env as {config.crm.token_env}=... "
              f"or in configs/default.yaml under crm.token, or pass --token.")

    print()
    sink = CameraCardsSink(config.crm, output_dir)
    for event in events:
        sink.on_event(event)
    deadline = time.monotonic() + 120
    while not sink.queue.empty() and time.monotonic() < deadline:
        time.sleep(0.2)
    sink.close()

    print(f"\nresult: sent={sink.sent} failed={sink.failed} "
          f"spooled={sink.spooled} skipped={sink.skipped}")
    if sink.last_error:
        print(f"last error: {sink.last_error}")
    return 0 if sink.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
