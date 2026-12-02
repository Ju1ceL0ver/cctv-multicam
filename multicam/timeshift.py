"""Camera time offset from fast walkers only (rotation fixed at 0, translation refit per shift)."""
import json, numpy as np
from refine_reg import correspondences, trk
reg0 = json.load(open('data/cam1_to_cam2.json'))
T0 = np.array(reg0['T_m'])

def speed_of(points_track_lookup):
    pass

# per-point speed on cam2 tracks (central difference, same sampling for both cameras)
spd = {}
for bi, b in enumerate(trk['cam2']):
    for i in range(1, len(b) - 1):
        dt = b[i + 1, 0] - b[i - 1, 0]
        if 0 < dt < 0.5:
            spd[(round(b[i, 0], 1), round(b[i, 1], 3), round(b[i, 2], 3))] = np.linalg.norm(b[i + 1, 1:] - b[i - 1, 1:]) / dt

res = []
for shift in np.arange(-1.6, 1.61, 0.1):
    t = T0.copy()
    for it in range(3):
        P1, P2, ids = correspondences(np.eye(2), t, shift, gate=0.8 if it == 0 else 0.6)
        if P1 is None:
            break
        t = np.median(P2 - P1, axis=0)
    if P1 is None:
        continue
    # speed of each matched cam2 point: finite difference inside its own pair sequence
    fast = np.zeros(len(P2), bool)
    for k in np.unique(ids):
        j = np.nonzero(ids == k)[0]
        if len(j) < 3:
            continue
        v = np.linalg.norm(np.diff(P2[j], axis=0), axis=1) / 0.2
        vv = np.r_[v[0], (v[:-1] + v[1:]) / 2, v[-1]]
        fast[j] = vv > 0.8
    d = np.linalg.norm(P1 + t - P2, axis=1)
    if fast.sum() < 50:
        continue
    res.append((np.median(d[fast]), shift, t, int(fast.sum()), np.median(d)))
    print('shift %+.1f s: T=(%.2f,%.2f) fast pts %4d median %.3f m | all pts median %.3f m' % (shift, t[0], t[1], fast.sum(), np.median(d[fast]), np.median(d)))
res.sort(key=lambda r: r[0])
print('BEST shift %+.1f s  T=(%.2f, %.2f)  fast-walker median %.3f m' % (res[0][1], res[0][2][0], res[0][2][1], res[0][0]))
