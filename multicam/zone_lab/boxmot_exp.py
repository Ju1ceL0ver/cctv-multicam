"""01.11: BoxMOT trackers in place of door_seg_track on the cached doorseg_c detections, scored like the live door.

The same detections (dsc_cache), the same live rules (lab4, live cfg) and the same live de-duplication; only the
association changes. Motion-only variants (no frames in the cache). Choose on train; test is printed but not used.
usage (machine, zone_lab, venv_sam3): ZL_CACHE=...\\data\\door_v2\\dsc_cache python boxmot_exp.py [name ...]"""
import json
import sys

import numpy as np

src = open('exp_queue.py').read().split('done = set()')[0]
exec(src)

LIVE = dict(SM=0.0, thr=.6, inh_overlap=.3, door_s=2.0, pair_s=3.0, rules_first=1, door_near=1.5, door_px=1,
            door_foot=['door'], door_foot_tol=5)
IMG = np.zeros((720, 1280, 3), np.uint8)


def make(name):
    from boxmot.trackers.bbox.bytetrack import ByteTrack
    from boxmot.trackers.bbox.botsort import BotSort
    from boxmot.trackers.bbox.deepocsort import DeepOcSort
    from boxmot.trackers.bbox.ocsort import OcSort
    base = dict(min_hits=1, det_thresh=.4)
    return {
        'ocsort': lambda: OcSort(max_age=15, **base),
        'ocsort30': lambda: OcSort(max_age=30, **base),
        'ocsort_byte': lambda: OcSort(max_age=15, use_byte=True, **base),
        'bytetrack': lambda: ByteTrack(track_thresh=.5, track_buffer=15, frame_rate=12, **base),
        'bytetrack30': lambda: ByteTrack(track_thresh=.5, track_buffer=30, frame_rate=12, **base),
        'botsort': lambda: BotSort(with_reid=False, use_cmc=False, track_buffer=15, frame_rate=12, **base),
        'botsort30': lambda: BotSort(with_reid=False, use_cmc=False, track_buffer=30, frame_rate=12, **base),
        'deepocsort': lambda: DeepOcSort(embedding_off=True, cmc_off=True, max_age=15, **base),
    }[name]()


def track_boxmot(by, name, cont=.4):
    tr, out = make(name), {}
    for k in range(max(by) + 1 if by else 0):
        ps = [p for p in by.get(k, []) if p[2] >= cont]
        dets = np.array([list(p[1]) + [p[2], 0] for p in ps], float).reshape(-1, 6)
        res = np.asarray(tr.update(dets, IMG)) if len(ps) else np.asarray(tr.update(np.zeros((0, 6)), IMG))
        keep = []
        for r in res.reshape(-1, res.shape[-1] if res.ndim > 1 else 8):
            j = int(r[7])
            if 0 <= j < len(ps):
                keep.append((int(r[4]), ps[j]))
        out[k] = keep
    return out


YC = os.path.join('..', 'data', 'door_v2', 'yolo_cache')


def load_mixed(tag, mode):
    """doorseg_c detections with yolo26x-seg people (yolo_cache.py): 'yolo' only yolo; 'split' a doorseg mask holding
    >= 2 yolo people (each >= 60 % inside it) is replaced by them; 'union' split + yolo people no doorseg mask covers"""
    os.environ['ZL_CACHE'], keep = YC, os.environ['ZL_CACHE']
    try:
        yo = L.load(tag)
    finally:
        os.environ['ZL_CACHE'] = keep
    if mode == 'yolo':
        return yo
    ds = L.load(tag)
    out = {}
    for k in set(ds) | set(yo):
        a, b, res = ds.get(k, []), [p for p in yo.get(k, []) if p[2] >= .5], []
        used = set()
        for p in a:
            inside = [j for j, q in enumerate(b) if (q[0] & p[0]).sum() >= .6 * max(1, q[0].sum())]
            if len(inside) >= 2:
                res += [b[j] for j in inside]; used.update(inside)
            else:
                res.append(p)
        if mode == 'union':
            for j, q in enumerate(b):
                if j not in used and all((q[0] & p[0]).sum() < .3 * max(1, q[0].sum()) for p in a):
                    res.append(q)
        out[k] = res
    return out


def live_filter(ev):
    told, out = [], []
    for e in sorted(ev, key=lambda e: e['t']):
        ke = e['t'] * 12.5
        mine = [x for x in told if str(x['w']) == str(e['w'])]
        if not ((mine and mine[-1]['kind'] == e['kind']) or
                any(x['kind'] == e['kind'] and abs(x['k'] - ke) <= 25 for x in mine)):
            out.append(e)
            told.append(dict(e, k=ke))
    return out


def score(rows):
    res = {}
    for role in ('train', 'test'):
        r_ = s_ = t_ = 0
        for t in TAGS:
            if d['tags'][t]['role'] != role:
                continue
            ev, _ = Q.events(rows[t], dict(Q.BASE4, **LIVE))
            m = R.match(dg(t, live_filter(ev)), dg(t, truth[t]))
            for k in ('in', 'out'):
                r_ += m[k][0]; s_ += m[k][1]; t_ += m[k][2]
        res[role] = [round(2 * r_ / max(1, s_ + t_), 4), r_, s_, t_]
    return res


if __name__ == '__main__':
    names = sys.argv[1:] or ['ours', 'ocsort', 'ocsort30', 'ocsort_byte', 'bytetrack', 'bytetrack30', 'botsort',
                             'botsort30', 'deepocsort']
    out = {}
    for name in names:
        try:
            if name == 'ours':
                rows = rows_for({'max_gap': 15, 'cont': .5})
            elif ':' in name:                       # e.g. split:ocsort, union:ours, yolo:ocsort
                mode, trk = name.split(':')
                if trk == 'ours':
                    from door_seg_track import Config
                    rows = {t: L.rows_of(L.track(load_mixed(t, mode), Config(max_gap=15), birth=.4, cont=.5))
                            for t in TAGS}
                else:
                    rows = {t: L.rows_of(track_boxmot(load_mixed(t, mode), trk, cont=.5)) for t in TAGS}
            else:
                rows = {t: L.rows_of(track_boxmot(L.load(t), name, cont=.5)) for t in TAGS}
            out[name] = score(rows)
        except Exception as exc:
            out[name] = 'error: %s' % str(exc)[:300]
        print(name, out[name], flush=True)
    json.dump(out, open('boxmot_results.json', 'w'), indent=1)
