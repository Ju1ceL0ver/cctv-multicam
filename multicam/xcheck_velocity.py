import json, numpy as np
from register import link
from crosscheck import to_floor
from topview import UNIT
calib = json.load(open('data/calib_final.json'))
det = dict(np.load('data/hour_dets.npz'))
trk = {c: link(det[c][:, 0], to_floor(det[c][:, 1:3], calib[c]) * UNIT) for c in ('cam1', 'cam2')}


def velocities(tracks):
    rows = []
    for tr in tracks:
        if len(tr) < 6:
            continue
        for i in range(2, len(tr) - 2):
            dt = tr[i + 2, 0] - tr[i - 2, 0]
            if dt <= 0 or dt > 1.2:
                continue
            v = (tr[i + 2, 1:] - tr[i - 2, 1:]) / dt
            if 0.4 < np.linalg.norm(v) < 2.5:                   # walking
                rows.append((round(tr[i, 0], 1), *tr[i, 1:], *v))
    return np.array(rows)


V1, V2 = velocities(trk['cam1']), velocities(trk['cam2'])
by1 = {}
for r in V1: by1.setdefault(r[0], []).append(r[1:])
by1 = {k: np.array(v) for k, v in by1.items()}
for name, A, T in (('rot0', np.eye(2), np.array([0.72, 7.28])), ('rot180', -np.eye(2), np.array([1.65, 5.15]))):
    cos, near = [], []
    for r in V2:
        P1 = by1.get(r[0])
        if P1 is None:
            continue
        pos = (A @ P1[:, :2].T).T + T
        d = np.linalg.norm(pos - r[1:3], axis=1)
        k = int(np.argmin(d))
        if d[k] < 0.5:
            v1 = A @ P1[k, 2:]
            cos.append(np.dot(v1, r[3:5]) / (np.linalg.norm(v1) * np.linalg.norm(r[3:5])))
            near.append(r[1:3])
    cos = np.array(cos)
    near = np.array(near)
    print('%-7s walking matches %4d | velocity direction agreement: median cos %.2f, share cos>0.7: %.2f, share cos<-0.7: %.2f'
          % (name, len(cos), np.median(cos) if len(cos) else np.nan, np.mean(cos > 0.7) if len(cos) else 0, np.mean(cos < -0.7) if len(cos) else 0))
    if len(near):
        print('        where (cam2 plan, m): x %.1f..%.1f, y %.1f..%.1f' % (near[:, 0].min(), near[:, 0].max(), near[:, 1].min(), near[:, 1].max()))
