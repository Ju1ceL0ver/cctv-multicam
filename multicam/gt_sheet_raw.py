"""Contact sheets of every per-camera track piece of a raw clip, for identity labelling.
Each row: piece id, camera, time span, floor start/end, and 6 crops across its life.

usage: gt_sheet_raw.py CLIP [TAG]  -> data/raw_clips/CLIP/sheet_XX.jpg + pieces.json"""
import sys, os, json, cv2, numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT); sys.path.insert(0, ROOT)
from person3d import Camera
from fusion2 import build
from clipdata import load, frames_needed

clip = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else 'yolo26x-seg'
dets, feats, meta = load(clip, tag)
raw_dets, _, _ = load(clip, tag, apply_sync=False)
cams = {c: Camera(c, json.load(open('data/calib_final.json'))) for c in ('cam1', 'cam2')}
per_cam, _ = build(cams, dets, feats)
items = sorted(per_cam['cam1'] + per_cam['cam2'], key=lambda it: it['t'][0])
wanted = {'cam1': set(), 'cam2': set()}
picks = []
for it in items:
    sel = np.unique(np.linspace(0, len(it['det']) - 1, 6).astype(int))
    ks = []
    for p in sel:
        di = int(it['det'][p])
        k = int(round(raw_dets[it['cam']][di, 0] * 25))
        wanted[it['cam']].add(k); ks.append((di, k))
    picks.append(ks)
frames = frames_needed(meta, wanted)
CH, PER = 170, 25
rows, index = [], []
for n, (it, ks) in enumerate(zip(items, picks)):
    tiles = []
    for di, k in ks:
        fr = frames[it['cam']].get(k)
        x1, y1, x2, y2 = (raw_dets[it['cam']][di, 1:5] / 2).astype(int)
        pad = int(0.12 * (y2 - y1))
        c = fr[max(0, y1 - pad):min(720, y2 + pad), max(0, x1 - pad):min(1280, x2 + pad)] if fr is not None else None
        if c is None or c.size == 0:
            c = np.zeros((CH, 60, 3), np.uint8)
        c = cv2.resize(c, (max(24, int(c.shape[1] * CH / c.shape[0])), CH))
        c = cv2.copyMakeBorder(c, 0, 0, 0, max(0, 100 - c.shape[1]), cv2.BORDER_CONSTANT)
        cv2.putText(c, '%.0f' % dets[it['cam']][di, 0], (2, CH - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(c)
    lab = np.zeros((CH, 190, 3), np.uint8)
    cv2.putText(lab, '#%d' % n, (6, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
    cv2.putText(lab, it['cam'], (6, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0) if it['cam'] == 'cam1' else (255, 160, 0), 2)
    cv2.putText(lab, '%.0f-%.0fs' % (it['t'][0], it['t'][-1]), (6, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(lab, '(%.1f,%.1f)>(%.1f,%.1f)' % (*it['xy'][0], *it['xy'][-1]), (6, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    rows.append(np.hstack([lab] + tiles))
    index.append({'piece': n, 'cam': it['cam'], 't0': float(it['t'][0]), 't1': float(it['t'][-1]),
                  'dets': [int(x) for x in it['det']]})
W = max(r.shape[1] for r in rows)
rows = [cv2.copyMakeBorder(r, 2, 2, 0, W - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
odir = os.path.join('data', 'raw_clips', clip)
for page in range(0, len(rows), PER):
    cv2.imwrite(os.path.join(odir, 'sheet_%02d.jpg' % (page // PER)), np.vstack(rows[page:page + PER]), [cv2.IMWRITE_JPEG_QUALITY, 85])
json.dump(index, open(os.path.join(odir, 'pieces_%s.json' % tag), 'w'))
print(clip, 'pieces', len(items), 'pages', (len(rows) + PER - 1) // PER)
