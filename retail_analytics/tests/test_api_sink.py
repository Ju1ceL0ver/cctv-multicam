"""The push sink must never lose an event, and must drain its backlog."""

from __future__ import annotations

import json

from retail_analytics.config import ApiConfig
from retail_analytics.sinks.api_sink import ApiSink
from retail_analytics.types import CrossingEvent, OccupancySnapshot


def make_event(track_id=1):
    return CrossingEvent(track_id=track_id, event="entry", role="customer",
                         staff_probability=0.1, detection_confidence=0.9,
                         box=(10, 20, 60, 200), foot=(35, 200), frame_index=5)


def make_sink(tmp_path, posts, enabled=True, **overrides):
    """`posts` receives every batch; return False from it to simulate an outage."""
    config = ApiConfig(push_enabled=enabled, push_flush_seconds=0.05,
                       push_batch_size=10, push_replay_seconds=0.05,
                       push_max_retries=1, **overrides)
    sink = ApiSink(config, tmp_path)
    sink._post = posts
    return sink


def drain(sink, timeout=5.0):
    import time
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not sink.queue.empty():
        time.sleep(0.02)
    time.sleep(0.2)


def test_events_reach_the_endpoint(tmp_path):
    sent = []
    sink = make_sink(tmp_path, lambda batch: (sent.extend(batch), True)[1])
    sink.on_event(make_event())
    sink.on_occupancy(OccupancySnapshot(1, 0, [1], []))
    drain(sink)
    sink.close()
    assert len(sent) == 2
    assert {item["kind"] for item in sent} == {"entrance_event", "occupancy"}


def test_the_envelope_carries_the_schema_and_site(tmp_path):
    sent = []
    sink = make_sink(tmp_path, lambda batch: (sent.extend(batch), True)[1],
                     site_id="shop-042")
    sink.on_event(make_event())
    drain(sink)
    sink.close()
    assert sent[0]["schema"] == "retail-analytics/v1"
    assert sent[0]["site_id"] == "shop-042"
    assert sent[0]["data"]["event"] == "entry"


def test_a_failed_post_spools_to_disk_instead_of_being_lost(tmp_path):
    sink = make_sink(tmp_path, lambda batch: False)
    sink.on_event(make_event())
    drain(sink)
    sink.close()
    spooled = list((tmp_path / "spool").glob("*.jsonl"))
    assert len(spooled) == 1
    assert len(spooled[0].read_text(encoding="utf-8").strip().splitlines()) == 1
    assert sink.failed == 1


def test_the_backlog_drains_once_the_endpoint_recovers(tmp_path):
    """The replay must happen even while new events keep arriving."""
    spool = tmp_path / "spool"
    spool.mkdir(parents=True, exist_ok=True)
    backlog = [{"schema": "retail-analytics/v1", "kind": "entrance_event",
                "data": {"n": index}} for index in range(3)]
    (spool / "20260101.jsonl").write_text(
        "\n".join(json.dumps(item) for item in backlog) + "\n", encoding="utf-8")

    sent = []
    sink = make_sink(tmp_path, lambda batch: (sent.extend(batch), True)[1])
    sink.on_event(make_event())
    drain(sink)
    sink.close()
    assert len(sent) >= 4, "3 spooled items plus the new one"
    assert not list(spool.glob("*.jsonl")), "the spool file should be gone"


def test_a_still_dead_endpoint_leaves_the_backlog_intact(tmp_path):
    spool = tmp_path / "spool"
    spool.mkdir(parents=True, exist_ok=True)
    (spool / "20260101.jsonl").write_text(
        json.dumps({"kind": "entrance_event", "data": {"n": 1}}) + "\n", encoding="utf-8")
    sink = make_sink(tmp_path, lambda batch: False)
    drain(sink)
    sink.close()
    remaining = (spool / "20260101.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(remaining) == 1


def test_stub_mode_does_not_leak_disk(tmp_path):
    """push_enabled: false must not spool: nothing would ever drain it.

    Events are already durable in the CSV and JSONL sinks; a spool that only
    grows is a disk leak, not a safety net.
    """
    config = ApiConfig(push_enabled=False, push_flush_seconds=0.05, push_replay_seconds=0.05)
    sink = ApiSink(config, tmp_path)
    for _ in range(50):
        sink.on_event(make_event())
        sink.on_occupancy(OccupancySnapshot(1, 0, [1], []))
    drain(sink)
    sink.close()
    assert sink.sent == 0 and sink.spooled == 0
    assert not list((tmp_path / "spool").glob("*.jsonl"))
