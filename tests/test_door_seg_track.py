"""Identity safety, displacement units, missing frames and export compatibility."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'multicam'))
from door_seg_track import Tracker, shifted_iou


def pred(x, dx=0, backward=None):
    m = np.zeros((184, 320), bool)
    m[25:50, int(x / 4):int(x / 4) + 10] = True
    return (m, np.array([x, 100, x + 40, 200], float), 0.9,
            np.array([-dx if backward is None else backward, 0.0]), np.array([dx, 0.0]))


def ids(tracker, tick, ps):
    return [pid for pid, _ in tracker.update(tick, ps)]


def test_offsets_follow_people_when_prediction_order_changes():
    tr = Tracker()
    assert ids(tr, 0, [pred(100, 16), pred(180, -16)]) == [1, 2]
    assert ids(tr, 1, [pred(164, -16), pred(116, 16)]) == [2, 1]
    assert ids(tr, 2, [pred(132, 16), pred(148, -16)]) == [1, 2]
    assert ids(tr, 3, [pred(132, -16), pred(148, 16)]) == [2, 1]


def test_two_detections_cannot_take_one_number():
    tr = Tracker()
    ids(tr, 0, [pred(100)])
    got = ids(tr, 1, [pred(100), pred(100)])
    assert len(set(got)) == 2
    assert 1 not in got  # exact tie: identity is uncertain


def test_forward_agreement_does_not_override_bad_backward_head():
    tr = Tracker()
    ids(tr, 0, [pred(100, 8)])
    assert ids(tr, 1, [pred(108, 8, backward=80)]) == [2]


def test_short_gap_recovered_without_hallucinated_observations():
    tr = Tracker()
    ids(tr, 0, [pred(100, 8)])
    assert ids(tr, 1, [pred(108, 8)]) == [1]
    assert tr.update(2, []) == []
    assert ids(tr, 3, [pred(124, 8)]) == [1]
    assert tr.stats['recovered'] == 1
    assert ids(tr, 29, [pred(124)]) == [2]


def test_large_jump_and_duplicate_tick_rejected():
    tr = Tracker()
    ids(tr, 0, [pred(100)])
    assert ids(tr, 1, [pred(300)]) == [2]
    with pytest.raises(ValueError):
        ids(tr, 1, [])


def test_translated_mask_uses_input_pixels_without_wrap():
    assert shifted_iou(pred(100)[0], pred(116)[0], [16, 0]) == 1.0
    assert shifted_iou(pred(100)[0], pred(116)[0], [1280, 0]) == 0.0


class Cap:
    def __init__(self, n):
        self.it = iter(range(n))

    def read(self):
        try:
            return True, next(self.it)
        except StopIteration:
            return False, None


def test_dormant_hypothesis_cannot_break_adjacent_continuation():
    from door_seg_track import Track
    tr = Tracker()
    old = pred(100)
    current = pred(100)
    current[0][:, 30:] = False  # normal mask shape change
    tr.tracks = {1: Track(1, 0, old, np.zeros(2)),
                 2: Track(2, 1, current, np.zeros(2))}
    tr.next_id, tr.tick = 3, 1
    assert ids(tr, 2, [pred(100)]) == [2]
    assert ids(tr, 3, [pred(100)]) == [2]
    assert tr.stats['births'] == 0


