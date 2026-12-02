"""Box math and the YOLO label format -- the annotator's foundation."""

from __future__ import annotations

from retail_analytics.annotate.boxes import (Box, read_yolo_labels, suppress_duplicates,
                                             write_yolo_labels)


def test_yolo_round_trip_preserves_the_box():
    box = Box(100, 200, 300, 500)
    line = box.to_yolo(1920, 1080)
    back = Box.from_yolo(line, 1920, 1080)
    assert abs(back.x1 - box.x1) < 0.5
    assert abs(back.y1 - box.y1) < 0.5
    assert abs(back.x2 - box.x2) < 0.5
    assert abs(back.y2 - box.y2) < 0.5


def test_yolo_coordinates_are_normalised_0_to_1():
    line = Box(0, 0, 1920, 1080).to_yolo(1920, 1080)
    _, cx, cy, w, h = (float(v) if i else int(v) for i, v in enumerate(line.split()))
    assert cx == 0.5 and cy == 0.5 and w == 1.0 and h == 1.0


def test_clamp_keeps_a_box_inside_the_frame():
    box = Box(-50, -50, 5000, 5000).clamp(1920, 1080)
    assert box.x1 == 0 and box.y1 == 0 and box.x2 == 1920 and box.y2 == 1080


def test_a_degenerate_box_is_flagged():
    assert Box(100, 100, 101, 200).is_degenerate()      # 1px wide: an accidental click
    assert not Box(100, 100, 140, 200).is_degenerate()


def test_iou_of_identical_boxes_is_one():
    box = Box(10, 10, 110, 110)
    assert box.iou(box) == 1.0


def test_iou_of_disjoint_boxes_is_zero():
    assert Box(0, 0, 10, 10).iou(Box(100, 100, 110, 110)) == 0.0


def test_suppress_duplicates_keeps_the_higher_confidence_box():
    boxes = [Box(10, 10, 110, 110, confidence=0.4), Box(12, 12, 112, 112, confidence=0.9)]
    kept = suppress_duplicates(boxes, iou_threshold=0.5)
    assert len(kept) == 1 and kept[0].confidence == 0.9


def test_suppress_duplicates_keeps_boxes_that_do_not_overlap():
    boxes = [Box(0, 0, 50, 50), Box(500, 500, 550, 550)]
    assert len(suppress_duplicates(boxes)) == 2


def test_write_then_read_labels_round_trips(tmp_path):
    path = tmp_path / "20260101" / "frame_0001.txt"
    boxes = [Box(10, 10, 110, 210), Box(300, 50, 500, 400)]
    write_yolo_labels(path, boxes, 1920, 1080)
    back = read_yolo_labels(path, 1920, 1080)
    assert len(back) == 2


def test_an_empty_box_list_still_writes_a_file():
    """An empty label file means 'confirmed: no people here' -- a real answer,
    not a missing one, and Ultralytics needs the file present for a negative."""
    import pathlib
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "frame_0002.txt"
        write_yolo_labels(path, [], 1920, 1080)
        assert path.exists()
        assert path.read_text(encoding="utf-8") == ""
        assert read_yolo_labels(path, 1920, 1080) == []


def test_degenerate_boxes_are_dropped_on_write(tmp_path):
    path = tmp_path / "frame_0003.txt"
    write_yolo_labels(path, [Box(10, 10, 12, 300), Box(10, 10, 200, 300)], 1920, 1080)
    assert len(read_yolo_labels(path, 1920, 1080)) == 1


def test_missing_label_file_reads_as_empty(tmp_path):
    assert read_yolo_labels(tmp_path / "nope.txt", 1920, 1080) == []


# ---- harvest confidence: the bug where the pipeline's own threshold ------
# ---- silently overrode the requested (low) harvest confidence -----------

def test_harvest_confidence_uses_the_requested_value_not_the_pipeline_default():
    from retail_analytics.annotate.harvest import effective_harvest_confidence

    # The pipeline's own confidence (0.25) must never leak in and override a
    # deliberately lower harvest request -- that is the exact bug this pins.
    assert effective_harvest_confidence(pipeline_confidence=0.25, requested=0.10) == 0.10


def test_harvest_confidence_also_honours_a_request_higher_than_the_pipeline():
    from retail_analytics.annotate.harvest import effective_harvest_confidence
    assert effective_harvest_confidence(pipeline_confidence=0.10, requested=0.30) == 0.30
