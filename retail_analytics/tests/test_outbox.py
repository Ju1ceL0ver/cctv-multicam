"""The CRM outbox: what it records, and that it cannot fill the disk."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta

import pytest

from retail_analytics.config import CrmConfig, OutboxConfig
from retail_analytics.sinks.crm_sink import CameraCardsSink, Card
from retail_analytics.sinks.outbox import CardOutbox
from retail_analytics.types import CrossingEvent


def make_card(event_id="abc12345", role="guest", event="detect"):
    return Card(fields={"tt": "NSK-01", "camera": "cam-1", "role": role,
                        "time": "2026-08-27 21:24:04", "probability": "0.9800",
                        "event": event}, event_id=event_id)


def jpeg(tmp_path, name="full.jpg", size=4096):
    path = tmp_path / name
    path.write_bytes(b"\xff\xd8\xff" + b"0" * size)
    return path


def make_outbox(tmp_path, **overrides):
    return CardOutbox(OutboxConfig(**overrides), tmp_path)


# ---- what is recorded ---------------------------------------------------

def test_a_card_records_the_exact_multipart_fields(tmp_path):
    outbox = make_outbox(tmp_path)
    photo = jpeg(tmp_path, "full.jpg")
    path = outbox.write(make_card(), photo, None, "dry_run")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["fields"] == {
        "tt": "NSK-01", "camera": "cam-1", "role": "guest",
        "time": "2026-08-27 21:24:04", "probability": "0.9800", "event": "detect"}
    assert record["status"] == "dry_run"


def test_both_images_are_stored_next_to_the_json(tmp_path):
    outbox = make_outbox(tmp_path)
    path = outbox.write(make_card(), jpeg(tmp_path, "full.jpg"),
                        jpeg(tmp_path, "crop.jpg"), "sent")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert set(record["files"]) == {"photo", "crop"}
    for name in record["files"].values():
        assert (path.parent / name).stat().st_size > 0


def test_images_are_hard_linked_not_copied(tmp_path):
    """Keeping snapshots/ and crm_outbox/ must cost one copy of the bytes."""
    outbox = make_outbox(tmp_path, link_instead_of_copy=True)
    source = jpeg(tmp_path, "full.jpg")
    path = outbox.write(make_card(), source, None, "sent")
    stored = path.parent / json.loads(path.read_text(encoding="utf-8"))["files"]["photo"]
    assert outbox.linked == 1 and outbox.copied == 0
    assert os.stat(stored).st_ino == os.stat(source).st_ino


def test_copying_can_be_forced(tmp_path):
    outbox = make_outbox(tmp_path, link_instead_of_copy=False)
    outbox.write(make_card(), jpeg(tmp_path, "full.jpg"), None, "sent")
    assert outbox.copied == 1 and outbox.linked == 0


def test_images_can_be_switched_off_to_save_space(tmp_path):
    outbox = make_outbox(tmp_path, save_photo=False, save_crop=False)
    path = outbox.write(make_card(), jpeg(tmp_path, "full.jpg"),
                        jpeg(tmp_path, "crop.jpg"), "dry_run")
    assert json.loads(path.read_text(encoding="utf-8"))["files"] == {}
    assert not list(path.parent.glob("*.jpg"))


def test_a_spooled_card_gets_its_status_corrected_when_it_lands(tmp_path):
    outbox = make_outbox(tmp_path)
    path = outbox.write(make_card(), None, None, "spooled", "connection refused")
    outbox.update_status(path, "sent", response={"ok": True, "data": {"id": 7}})
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["status"] == "sent" and record["response"]["data"]["id"] == 7


def test_the_ledger_and_the_summary_track_every_card(tmp_path):
    outbox = make_outbox(tmp_path)
    outbox.write(make_card("a"), None, None, "sent")
    outbox.write(make_card("b"), None, None, "failed", "HTTP 400")
    summary = outbox.summary()
    assert summary["cards"] == 2
    assert summary["by_status"] == {"sent": 1, "failed": 1}


def test_the_index_is_browsable_and_names_the_fields(tmp_path):
    outbox = make_outbox(tmp_path)
    outbox.write(make_card(), jpeg(tmp_path, "full.jpg"), None, "dry_run")
    outbox.write_index("dry run (nothing sent)")
    page = (tmp_path / "crm_outbox" / "index.html").read_text(encoding="utf-8")
    assert "NSK-01" in page and "dry_run" in page and "dry run (nothing sent)" in page


def test_an_empty_outbox_still_renders(tmp_path):
    outbox = make_outbox(tmp_path)
    outbox.write_index()
    assert "Nothing collected yet" in (tmp_path / "crm_outbox" / "index.html").read_text(encoding="utf-8")


def test_a_disabled_outbox_writes_nothing(tmp_path):
    outbox = make_outbox(tmp_path, enabled=False)
    assert outbox.write(make_card(), jpeg(tmp_path), None, "sent") is None
    assert not list((tmp_path / "crm_outbox").glob("2*"))


# ---- retention ----------------------------------------------------------

def seed_day(outbox, day: str, count: int, size: int = 4096):
    directory = outbox.root / day
    directory.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        (directory / f"{index:04d}.json").write_text('{"fields":{}}', encoding="utf-8")
        (directory / f"{index:04d}_photo.jpg").write_bytes(b"0" * size)
    return directory


def test_days_older_than_max_days_are_dropped(tmp_path):
    outbox = make_outbox(tmp_path, max_days=7, max_cards=0, max_megabytes=0)
    old = (datetime.now() - timedelta(days=30)).strftime("%Y%m%d")
    recent = datetime.now().strftime("%Y%m%d")
    seed_day(outbox, old, 3)
    seed_day(outbox, recent, 3)
    outbox.prune()
    assert not (outbox.root / old).exists()
    assert (outbox.root / recent).exists()


def test_the_card_count_limit_drops_the_oldest_days_first(tmp_path):
    outbox = make_outbox(tmp_path, max_days=0, max_cards=5, max_megabytes=0)
    for offset in (3, 2, 1, 0):
        seed_day(outbox, (datetime.now() - timedelta(days=offset)).strftime("%Y%m%d"), 4)
    outbox.prune()
    assert outbox.card_count() <= 5
    remaining = sorted(p.name for p in outbox.root.iterdir() if p.is_dir())
    assert remaining[-1] == datetime.now().strftime("%Y%m%d"), "newest must survive"


def test_the_size_limit_is_enforced(tmp_path):
    outbox = make_outbox(tmp_path, max_days=0, max_cards=0, max_megabytes=1)
    for offset in (3, 2, 1, 0):
        seed_day(outbox, (datetime.now() - timedelta(days=offset)).strftime("%Y%m%d"),
                 count=4, size=200_000)          # ~800 KB per day
    outbox.prune()
    assert outbox.size_bytes() <= 1024 * 1024


def test_pruning_never_removes_the_only_remaining_day(tmp_path):
    """Today's cards must survive even if today alone exceeds the limit."""
    outbox = make_outbox(tmp_path, max_days=0, max_cards=1, max_megabytes=0)
    seed_day(outbox, datetime.now().strftime("%Y%m%d"), 50)
    outbox.prune()
    assert outbox.card_count() == 50


def test_retention_runs_automatically_as_cards_are_written(tmp_path):
    outbox = make_outbox(tmp_path, max_days=1, max_cards=0, max_megabytes=0)
    stale = (datetime.now() - timedelta(days=10)).strftime("%Y%m%d")
    seed_day(outbox, stale, 5)
    outbox.write(make_card(), None, None, "sent")
    assert not (outbox.root / stale).exists()


# ---- through the sink ---------------------------------------------------

def test_dry_run_collects_the_card_and_sends_nothing(tmp_path):
    config = CrmConfig(enabled=True, dry_run=True, token="", snapshot_wait_seconds=0.2,
                       replay_seconds=0.05)
    sink = CameraCardsSink(config, tmp_path)
    photo = jpeg(tmp_path, "full.jpg")
    sink.on_event(CrossingEvent(
        track_id=1, global_id=1, event="entry", role="customer", staff_probability=0.02,
        detection_confidence=0.9, box=(1, 2, 3, 4), foot=(2, 4), frame_index=1,
        snapshot_full=str(photo)))
    import time
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not sink.queue.empty():
        time.sleep(0.02)
    time.sleep(0.3)
    sink.close()

    summary = sink.outbox.summary()
    assert summary["cards"] == 1 and summary["by_status"] == {"dry_run": 1}
    assert not list((tmp_path / "crm_spool").glob("*.jsonl")), "dry run must not spool"
    assert (sink.outbox.root / "index.html").is_file()


def test_a_filtered_event_leaves_no_trace_in_the_outbox(tmp_path):
    """The outbox holds what we send, not everything the pipeline saw."""
    config = CrmConfig(enabled=True, dry_run=True, send_roles=("staff",),
                       snapshot_wait_seconds=0.1, replay_seconds=0.05)
    sink = CameraCardsSink(config, tmp_path)
    sink.on_event(CrossingEvent(
        track_id=1, global_id=1, event="exit", role="customer", staff_probability=0.02,
        detection_confidence=0.9, box=(1, 2, 3, 4), foot=(2, 4), frame_index=1,
        snapshot_full=str(jpeg(tmp_path, "full.jpg"))))
    import time
    time.sleep(0.4)
    sink.close()
    assert sink.outbox.summary()["cards"] == 0 and sink.skipped == 1


# ---- occupancy is written on change, not on a metronome ------------------

def test_occupancy_is_only_emitted_when_it_changes():
    """The old 5-second metronome wrote ~7000 identical lines a day."""
    from retail_analytics.types import OccupancySnapshot

    emitted = []

    class Signature:
        """Mirrors RealtimeRunner._tick's dedup, without booting the pipeline."""

        def __init__(self):
            self.last = None
            self.last_at = 0.0

        def offer(self, snapshot, now):
            signature = (tuple(snapshot.customer_ids), tuple(snapshot.staff_ids),
                         snapshot.recording, snapshot.session_id)
            if signature != self.last or now - self.last_at >= 300.0:
                emitted.append(snapshot)
                self.last, self.last_at = signature, now

    gate = Signature()
    for step in range(60):                       # five minutes of an empty shop
        gate.offer(OccupancySnapshot(0, 0, [], []), now=step * 5.0)
    assert len(emitted) == 1, "an unchanging shop must not write 60 lines"

    gate.offer(OccupancySnapshot(1, 0, [7], []), now=305.0)
    assert len(emitted) == 2, "a real change must be recorded"


def test_a_card_that_spooled_then_landed_reads_as_sent(tmp_path):
    """The ledger line is written before the POST; it must not stay stale."""
    outbox = make_outbox(tmp_path)
    path = outbox.write(make_card("deadbeef"), None, None, "pending")
    assert outbox.summary()["by_status"] == {"pending": 1}

    outbox.update_status(path, "sent", response={"ok": True, "data": {"id": 3}})
    assert outbox.summary()["by_status"] == {"sent": 1}
    assert outbox.read_ledger()[0]["status"] == "sent"
    assert len(outbox.read_ledger()) == 1, "an update must not add a second card"

    outbox.write_index()
    page = (outbox.root / "index.html").read_text(encoding="utf-8")
    assert 'class="st sent"' in page and "pending" not in page


def test_a_failure_reason_reaches_the_ledger(tmp_path):
    outbox = make_outbox(tmp_path)
    path = outbox.write(make_card("cafe0001"), None, None, "pending")
    outbox.update_status(path, "failed", "HTTP 400 tt is required")
    row = outbox.read_ledger()[0]
    assert row["status"] == "failed" and "tt is required" in row["error"]
