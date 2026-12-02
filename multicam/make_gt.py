"""Detection-level identity ground truth for the 15:52:36 clip, read by eye from
per-track contact sheets (gt_sheet_*.jpg). Independent of tracker indices: the
identity is attached to detections, so trackers can change and still be scored.
  A bald man, dark jacket with white pattern     B woman, beige jacket, grey bob
  C big man, light-blue shirt                    D passer-by in black puffer, mall gallery"""
import json, numpy as np
from person3d import Camera
from fusion2 import build
ITEM_GT = {0: 'A', 1: 'B', 2: 'A', 3: 'D', 4: 'D', 5: 'A', 6: 'B', 7: 'B', 8: 'B', 9: 'B', 10: 'B', 11: 'C', 12: 'B',
           13: 'A', 14: 'C', 15: 'B', 16: 'A', 17: 'A', 18: 'B', 19: 'B', 20: 'A', 21: 'B', 22: 'A',
           23: 'A', 24: 'B', 25: 'B', 26: 'D', 27: 'B', 28: 'A', 29: 'C', 30: 'A', 32: 'C', 33: 'C', 34: 'A',
           35: 'C', 36: 'B', 38: 'A', 39: 'B', 40: 'A', 41: 'B', 42: 'B', 43: 'C', 44: 'B', 45: 'B', 46: 'A',
           47: 'A', 48: 'C'}
SPLIT = {31: [(16.5, 'C', 'A')], 37: [(48.5, 'C', 'B')]}      # identity swaps inside one tracker piece
calib = json.load(open('data/calib_final.json'))
cams = {c: Camera(c, calib) for c in ('cam1', 'cam2')}
z = dict(np.load('data/clip/dets25.npz'))
dets = {c: z[c] for c in ('cam1', 'cam2')}
per_cam, _ = build(cams, dets, {c: z[c + '_feat'] for c in ('cam1', 'cam2')})
items = per_cam['cam1'] + per_cam['cam2']
gt = {'cam1': {}, 'cam2': {}}
for n, it in enumerate(items):
    d = dets[it['cam']]
    for di in it['det']:
        di = int(di)
        if d[di, 3] - d[di, 1] < 15:          # degenerate zero-width boxes are junk, not a person
            continue
        if n in SPLIT:
            (ts, before, after), = SPLIT[n]
            gt[it['cam']][di] = before if d[di, 0] < ts else after
        elif n in ITEM_GT:
            gt[it['cam']][di] = ITEM_GT[n]
json.dump({c: {str(k): v for k, v in g.items()} for c, g in gt.items()}, open('data/clip/gt_identity.json', 'w'))
for c in gt:
    vals, cnt = np.unique(list(gt[c].values()), return_counts=True)
    print(c, dict(zip(vals, cnt)))
