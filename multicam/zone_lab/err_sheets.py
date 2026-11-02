"""01.11: every remaining error of the live door (live cfg + live de-duplication, as boxmot_exp.score) as one picture:
six frames t-3 .. t+2 s, each track's mask with its number and side (green inside / magenta outside / grey none),
yolo26x-seg boxes in yellow, the truth and the system's crossings near t written on top.
-> ../data/door_v2/err_sheets/<n>.jpg + index.json.  usage (zone_lab, ZL_CACHE set): err_sheets.py [train|test|all]"""
import json
import os
import sys

import cv2
import numpy as np

from boxmot_exp import *                                     # exp_queue machinery, LIVE, live_filter, load_mixed
from door_seg_track import Config as TC

ROLE = sys.argv[1] if len(sys.argv) > 1 else 'train'
OUT = os.path.join('..', 'data', 'door_v2', 'err_sheets'); os.makedirs(OUT, exist_ok=True)
FPS, W, H = 12.5, 640, 360
COL = {'in': (0, 200, 0), 'out': (200, 0, 200), None: (150, 150, 150)}
index, n = [], 0
for t in TAGS:
    role = d['tags'][t]['role']
    if ROLE != 'all' and role != ROLE:
        continue
    tracks = L.track(L.load(t), TC(max_gap=15), birth=.4, cont=.5)
    ev, sides = Q.events(L.rows_of(tracks), dict(Q.BASE4, **LIVE))
    ev, tr = dg(t, live_filter(ev)), dg(t, truth[t])
    errs = []
    for kind in ('in', 'out'):
        P = [e for e in ev if e['kind'] == kind]; T = [x for x in tr if x['kind'] == kind]
        pairs = sorted((abs(a['t'] - b['t']), i, j) for i, a in enumerate(P) for j, b in enumerate(T) if abs(a['t'] - b['t']) <= 6)
        ui, uj = set(), set()
        for _, i, j in pairs:
            if i in ui or j in uj: continue
            ui.add(i); uj.add(j)
        errs += [('false', P[i]) for i in range(len(P)) if i not in ui] + [('missed', T[j]) for j in range(len(T)) if j not in uj]
    if not errs:
        continue
    os.environ['ZL_CACHE'], keep = YC, os.environ['ZL_CACHE']
    try:
        yo = L.load(t)
    finally:
        os.environ['ZL_CACHE'] = keep
    cap = cv2.VideoCapture(os.path.join('..', 'data', 'sam31_door', t, 'cam1', 'video.mp4'))
    nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for what, e in sorted(errs, key=lambda x: x[1]['t']):
        tiles = []
        for dt in (-3, -2, -1, 0, 1, 2):
            k = int(np.clip((e['t'] + dt) * FPS, 0, nfr - 1))
            cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, f = cap.read()
            img = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) if ok else np.zeros((H, W, 3), np.uint8)
            for pid, pr in tracks.get(k, []):
                m = cv2.resize(pr[0][:180].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                s = next((sides[(str(pid), kk)] for kk in (k, k - 1, k - 2) if (str(pid), kk) in sides), None)
                c = COL.get(s, COL[None])
                img[m] = (.55 * img[m] + .45 * np.array(c)).astype(np.uint8)
                ys, xs = np.nonzero(m)
                if len(ys):
                    cv2.putText(img, str(pid), (int(xs.mean()), int(ys.min()) + 14), 0, .5, (255, 255, 255), 2)
            for p in yo.get(k, []):
                if p[2] >= .5:
                    x1, y1, x2, y2 = [int(v / 2) for v in p[1]]
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 230, 255), 1)
            cv2.putText(img, '%+d s' % dt, (8, 22), 0, .7, (255, 255, 255), 2)
            tiles.append(img)
        sheet = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
        near = lambda xs: ' '.join('%s%.1f' % (x['kind'], x['t'] - e['t']) for x in xs if abs(x['t'] - e['t']) <= 6)
        head = '%s %s %s t=%.1f | truth: %s | system: %s' % (what, e['kind'], t, e['t'], near(tr), near(ev))
        sheet = np.vstack([np.zeros((34, sheet.shape[1], 3), np.uint8), sheet])
        cv2.putText(sheet, head, (8, 24), 0, .7, (255, 255, 255), 2)
        name = '%03d' % n; n += 1
        cv2.imwrite(os.path.join(OUT, name + '.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
        index.append(dict(n=name, tag=t, role=role, t=round(e['t'], 1), kind=e['kind'], what=what))
        print(name, what, e['kind'], t, round(e['t'], 1), flush=True)
    cap.release()
json.dump(index, open(os.path.join(OUT, 'index.json'), 'w'), indent=1)
