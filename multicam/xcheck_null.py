import json, numpy as np
from scipy.spatial import cKDTree
from crosscheck import to_floor
from topview import UNIT
calib = json.load(open('data/calib_final.json'))
det = dict(np.load('data/hour_dets.npz'))
f1 = np.c_[np.round(det['cam1'][:, 0], 1), to_floor(det['cam1'][:, 1:3], calib['cam1']) * UNIT]
f2 = np.c_[np.round(det['cam2'][:, 0], 1), to_floor(det['cam2'][:, 1:3], calib['cam2']) * UNIT]
by1, by2 = {}, {}
for r in f1: by1.setdefault(r[0], []).append(r[1:])
for r in f2: by2.setdefault(r[0], []).append(r[1:])
by1 = {k: np.array(v) for k, v in by1.items()}; by2 = {k: np.array(v) for k, v in by2.items()}


def match_rate(A, T, shift=0.0, radius=0.5):
    hit = tot = 0
    for t, P2 in by2.items():
        P1 = by1.get(round(t + shift, 1))
        if P1 is None:
            continue
        Q = (A @ P1.T).T + T
        d, _ = cKDTree(Q).query(P2)
        # only cam2 points that fall where cam1 could see: within 1.5 m of some mapped cam1 point at ANY time is
        # too loose; use points inside the mapped cam1 detections' bounding hull of this frame's neighbourhood
        tot += len(P2); hit += int((d < radius).sum())
    return hit / max(1, tot), tot


cands = {'rot0 (0.62,7.38)': (np.eye(2), np.array([0.62, 7.38])),
         'rot180 (1.65,5.05)': (-np.eye(2), np.array([1.65, 5.05]))}
for name, (A, T) in cands.items():
    real, n = match_rate(A, T)
    nulls = [match_rate(A, T, shift=s)[0] for s in (-60, -30, 30, 60)]
    print('%-20s match rate %.3f  vs time-shifted null %.3f (+/- %.3f)  -> lift %.1fx   [%d cam2 points]'
          % (name, real, np.mean(nulls), np.std(nulls), real / max(1e-6, np.mean(nulls)), n))
# refine translation for the better hypothesis by grid search around it
for name, (A, T) in cands.items():
    best = None
    for dx in np.arange(-1.0, 1.01, 0.1):
        for dy in np.arange(-1.0, 1.01, 0.1):
            r, _ = match_rate(A, T + [dx, dy], radius=0.4)
            if best is None or r > best[0]:
                best = (r, T + [dx, dy])
    print('%-20s refined T=(%.2f, %.2f) match rate %.3f' % (name, best[1][0], best[1][1], best[0]))
