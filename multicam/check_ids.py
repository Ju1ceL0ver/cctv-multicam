import cv2, json, sys, numpy as np
from person3d import Camera
from fusion2 import build, fuse
calib = json.load(open('data/calib_final.json'))
cams = {c: Camera(c, calib) for c in ('cam1', 'cam2')}
z = dict(np.load('data/clip/dets25.npz'))
dets = {c: z[c] for c in ('cam1', 'cam2')}
per_cam, _ = build(cams, dets, {c: z[c + '_feat'] for c in ('cam1', 'cam2')})
segs, people, _ = fuse(per_cam)
items = per_cam['cam1'] + per_cam['cam2']
owner = {}
for pid, p in enumerate(people):
    for s in p['segments']:
        owner[s] = pid
label = {'cam1': {}, 'cam2': {}}
for si, s in enumerate(segs):
    for m in s['members']:
        for di in items[m]['det']:
            label[items[m]['cam']][int(di)] = owner[si]
times = [float(x) for x in sys.argv[1:]] or [20.0, 40.0, 50.0]
rows = []
for T in times:
    tiles = []
    for cam in ('cam1', 'cam2'):
        d = dets[cam]
        idx = np.nonzero(np.abs(d[:, 0] - T) < 1e-3)[0]
        cap = cv2.VideoCapture('data/clip/%s_155236.mp4' % cam)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(T * 25))); ok, fr = cap.read()
        desc = []
        for k, i in enumerate(idx):
            pid = label[cam].get(int(i))
            x1, y1, x2, y2 = d[i, 1:5].astype(int)
            col = (0, 255, 255) if pid is not None else (0, 0, 255)
            cv2.rectangle(fr, (x1, y1), (x2, y2), col, 5)
            cv2.putText(fr, 'd%d P%s' % (k, pid if pid is not None else '-'), (x1, max(60, y1 - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.2, col, 6)
            desc.append('d%d->P%s' % (k, pid))
        print('t=%.0f %s: %s' % (T, cam, ', '.join(desc)))
        tiles.append(cv2.resize(fr, (1280, 720)))
    rows.append(np.hstack(tiles))
cv2.imwrite('data/clip/ids_check.jpg', np.vstack(rows))
