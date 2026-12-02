"""Contact sheets of every per-camera track piece (item) for identity ground truth:
4 crops across the item's life + id, camera, time span."""
import cv2, json, numpy as np
from person3d import Camera
from fusion2 import build
calib = json.load(open('data/calib_final.json'))
cams = {c: Camera(c, calib) for c in ('cam1', 'cam2')}
z = dict(np.load('data/clip/dets25.npz'))
dets = {c: z[c] for c in ('cam1', 'cam2')}
per_cam, _ = build(cams, dets, {c: z[c + '_feat'] for c in ('cam1', 'cam2')})
items = per_cam['cam1'] + per_cam['cam2']
frames = {}
for cam in ('cam1', 'cam2'):
    cap = cv2.VideoCapture('data/clip/%s_155236.mp4' % cam)
    fs = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fs.append(cv2.resize(f, (1280, 720)))
    frames[cam] = fs
CH = 150
rows = []
for n, it in enumerate(items):
    d = dets[it['cam']]
    picks = np.linspace(0, len(it['det']) - 1, 4).astype(int)
    tiles = []
    for p in picks:
        di = int(it['det'][p])
        k = int(round(d[di, 0] * 25))
        fr = frames[it['cam']][min(k, len(frames[it['cam']]) - 1)]
        x1, y1, x2, y2 = (d[di, 1:5] / 2).astype(int)
        pad = int(0.15 * (y2 - y1))
        c = fr[max(0, y1 - pad):min(720, y2 + pad), max(0, x1 - pad):min(1280, x2 + pad)]
        if c.size == 0:
            c = np.zeros((CH, 60, 3), np.uint8)
        c = cv2.resize(c, (max(20, int(c.shape[1] * CH / c.shape[0])), CH))
        c = cv2.copyMakeBorder(c, 0, 0, 0, max(0, 110 - c.shape[1]), cv2.BORDER_CONSTANT)
        cv2.putText(c, '%.1f' % d[di, 0], (2, CH - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(c)
    label = np.zeros((CH, 170, 3), np.uint8)
    cv2.putText(label, 'item %d' % n, (6, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(label, it['cam'], (6, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if it['cam'] == 'cam1' else (255, 160, 0), 2)
    cv2.putText(label, '%.1f-%.1fs' % (it['t'][0], it['t'][-1]), (6, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    row = np.hstack([label] + tiles)
    rows.append(row)
W = max(r.shape[1] for r in rows)
rows = [cv2.copyMakeBorder(r, 2, 2, 0, W - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
half = (len(rows) + 1) // 2
for part, chunk in enumerate((rows[:half], rows[half:])):
    cols = [np.vstack(chunk[i::2]) if len(chunk[i::2]) else None for i in range(2)]
    h = max(c.shape[0] for c in cols if c is not None)
    cols = [cv2.copyMakeBorder(c, 0, h - c.shape[0], 10, 0, cv2.BORDER_CONSTANT) for c in cols if c is not None]
    cv2.imwrite('data/clip/gt_sheet_%d.jpg' % part, np.hstack(cols))
print(len(items), 'items;', 'cam1', len(per_cam['cam1']), 'cam2', len(per_cam['cam2']))
