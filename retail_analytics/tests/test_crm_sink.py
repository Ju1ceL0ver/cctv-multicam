"""Refloor CRM camera-cards mapping and delivery.

Contract under test: https://crm.refloor-nsk.ru/pub/docs/cam/
"""

from __future__ import annotations

import json
import time
from datetime import datetime

import pytest

from retail_analytics.config import CrmConfig
from retail_analytics.sinks.crm_sink import CameraCardsSink, Card, card_from_event
from retail_analytics.types import CrossingEvent


def make_event(role="customer", event="entry", unmatched=False, staff_p=0.05, **kw):
    return CrossingEvent(
        track_id=1, global_id=1, event=event, role=role, staff_probability=staff_p,
        detection_confidence=0.9, box=(10, 20, 60, 200), foot=(35, 200),
        frame_index=5, unmatched=unmatched,
        moment=datetime(2026, 8, 24, 16, 0, 0).astimezone(), **kw)


# ---- field mapping ------------------------------------------------------

def test_a_customer_entry_maps_onto_the_api_fields():
    config = CrmConfig(tt="NSK-01", camera_code="cam-3")
    card = card_from_event(make_event(role="customer"), config)
    assert card.fields == {
        "tt": "NSK-01", "camera": "cam-3", "role": "guest",
        "time": "2026-08-24 16:00:00", "probability": "0.9500", "event": "detect",
    }


def test_staff_maps_to_employee_and_exit_to_left():
    config = CrmConfig()
    card = card_from_event(make_event(role="staff", event="exit", staff_p=0.91), config)
    assert card.fields["role"] == "employee"
    assert card.fields["event"] == "left"


def test_probability_is_confidence_in_the_role_that_was_sent():
    """For a guest, staff_probability 0.05 means 95% sure they are a guest."""
    config = CrmConfig()
    assert card_from_event(make_event(role="customer", staff_p=0.05), config
                           ).fields["probability"] == "0.9500"
    assert card_from_event(make_event(role="staff", staff_p=0.91), config
                           ).fields["probability"] == "0.9100"


def test_the_role_is_always_one_the_api_accepts():
    config = CrmConfig()
    for role in ("staff", "customer", "passerby", "unknown"):
        card = card_from_event(make_event(role=role), config)
        assert card.fields["role"] in ("employee", "guest"), role


def test_the_time_format_matches_the_documented_example():
    card = card_from_event(make_event(), CrmConfig())
    datetime.strptime(card.fields["time"], "%Y-%m-%d %H:%M:%S")


# ---- filtering ----------------------------------------------------------

def test_an_exit_is_sent_even_when_the_entry_was_never_seen():
    """Counting people out must not depend on identity having held.

    The tracker loses identity far more often than the crossing detector fires
    falsely, so discarding these would drop real exits and let the in/out count
    drift upward forever.
    """
    card = card_from_event(make_event(event="exit", unmatched=True), CrmConfig())
    assert card is not None
    assert card.fields["event"] == "left"


def test_unmatched_exits_can_still_be_filtered_out():
    config = CrmConfig(skip_unmatched_exits=True)
    assert card_from_event(make_event(event="exit", unmatched=True), config) is None


def test_directions_can_be_switched_off_independently():
    assert card_from_event(make_event(event="exit"), CrmConfig(send_exit=False)) is None
    assert card_from_event(make_event(event="entry"), CrmConfig(send_exit=False)) is not None
    assert card_from_event(make_event(event="entry"), CrmConfig(send_entry=False)) is None


def test_roles_can_be_filtered():
    config = CrmConfig(send_roles=("staff",))
    assert card_from_event(make_event(role="customer"), config) is None
    assert card_from_event(make_event(role="staff"), config) is not None


# ---- delivery -----------------------------------------------------------

def image(tmp_path, name="full.jpg"):
    path = tmp_path / name
    path.write_bytes(b"\xff\xd8\xff" + b"0" * 512)     # a JPEG-ish blob
    return str(path)


def make_sink(tmp_path, posts, **overrides):
    defaults = dict(enabled=True, token="test-token", snapshot_wait_seconds=0.3,
                    replay_seconds=0.05, max_retries=1, retry_backoff_seconds=0.01)
    defaults.update(overrides)
    sink = CameraCardsSink(CrmConfig(**defaults), tmp_path)
    sink._post = posts
    return sink


def drain(sink, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not sink.queue.empty():
        time.sleep(0.02)
    time.sleep(0.15)


def test_a_card_reaches_the_endpoint(tmp_path):
    sent = []
    sink = make_sink(tmp_path, lambda card: (sent.append(card), True)[1])
    sink.on_event(make_event(snapshot_full=image(tmp_path)))
    drain(sink)
    sink.close()
    assert len(sent) == 1 and sent[0].fields["role"] == "guest"


def test_a_filtered_event_never_reaches_the_endpoint(tmp_path):
    sent = []
    sink = make_sink(tmp_path, lambda card: (sent.append(card), True)[1],
                     send_roles=("staff",))
    sink.on_event(make_event(role="customer"))
    drain(sink)
    sink.close()
    assert sent == [] and sink.skipped == 1


def test_an_unmatched_exit_does_reach_the_endpoint(tmp_path):
    sent = []
    sink = make_sink(tmp_path, lambda card: (sent.append(card), True)[1])
    sink.on_event(make_event(event="exit", unmatched=True))
    drain(sink)
    sink.close()
    assert len(sent) == 1 and sink.skipped == 0


def test_a_failed_card_is_spooled_not_lost(tmp_path):
    sink = make_sink(tmp_path, lambda card: False)
    sink.on_event(make_event(snapshot_full=image(tmp_path)))
    drain(sink)
    sink.close()
    spooled = list((tmp_path / "crm_spool").glob("*.jsonl"))
    assert len(spooled) == 1
    row = json.loads(spooled[0].read_text(encoding="utf-8").strip())
    # Images are referenced by path, not inlined -- a card must not carry MBs.
    assert row["photo"].endswith("full.jpg")
    assert row["fields"]["tt"] == "NSK-01"


def test_the_spool_replays_once_the_crm_is_reachable(tmp_path):
    spool = tmp_path / "crm_spool"
    spool.mkdir(parents=True)
    (spool / "20260824.jsonl").write_text(
        Card(fields={"tt": "NSK-01", "camera": "cam-1", "role": "guest",
                     "time": "2026-08-24 16:00:00"}).to_json() + "\n", encoding="utf-8")
    sent = []
    sink = make_sink(tmp_path, lambda card: (sent.append(card), True)[1])
    drain(sink)
    sink.close()
    assert len(sent) == 1
    assert not list(spool.glob("*.jsonl"))


def test_spooled_order_is_preserved_when_the_crm_is_still_down(tmp_path):
    spool = tmp_path / "crm_spool"
    spool.mkdir(parents=True)
    rows = [Card(fields={"tt": "T", "camera": "c", "role": "guest", "time": str(i)}).to_json()
            for i in range(3)]
    (spool / "20260824.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    sink = make_sink(tmp_path, lambda card: False)
    drain(sink)
    sink.close()
    remaining = (spool / "20260824.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(remaining) == 3
    assert json.loads(remaining[0])["fields"]["time"] == "0"


def test_waiting_for_a_snapshot_gives_up_rather_than_hanging(tmp_path):
    sink = make_sink(tmp_path, lambda card: True, snapshot_wait_seconds=0.2)
    started = time.monotonic()
    assert sink._wait_for_file(str(tmp_path / "never_written.jpg")) is None
    assert time.monotonic() - started < 2.0
    sink.close()


def test_a_snapshot_that_appears_late_is_still_attached(tmp_path):
    """The encoder writes on another thread, so the file can arrive after the event."""
    from threading import Timer
    sink = make_sink(tmp_path, lambda card: True, snapshot_wait_seconds=3.0)
    late = tmp_path / "late.jpg"
    Timer(0.4, lambda: late.write_bytes(b"\xff\xd8\xff" + b"0" * 256)).start()
    found = sink._wait_for_file(str(late))
    assert found is not None and found.name == "late.jpg"
    sink.close()


def test_an_oversized_image_is_dropped_not_rejected_by_the_api(tmp_path):
    sink = make_sink(tmp_path, lambda card: True, snapshot_wait_seconds=0.2,
                     max_file_bytes=100)
    big = tmp_path / "big.jpg"
    big.write_bytes(b"0" * 5000)
    assert sink._wait_for_file(str(big)) is None
    sink.close()


def test_dry_run_sends_nothing_and_reports_success(tmp_path):
    sink = CameraCardsSink(CrmConfig(enabled=True, dry_run=True, token="",
                                     snapshot_wait_seconds=0.1, replay_seconds=0.05), tmp_path)
    sink.on_event(make_event(snapshot_full=image(tmp_path)))
    drain(sink)
    sink.close()
    assert sink.sent == 1 and sink.failed == 0
    assert not list((tmp_path / "crm_spool").glob("*.jsonl"))


def test_without_a_token_cards_spool_instead_of_being_dropped(tmp_path):
    sink = CameraCardsSink(CrmConfig(enabled=True, token="", snapshot_wait_seconds=0.1,
                                     replay_seconds=0.05), tmp_path)
    sink.on_event(make_event())
    drain(sink)
    sink.close()
    assert sink.sent == 0 and sink.spooled == 1
