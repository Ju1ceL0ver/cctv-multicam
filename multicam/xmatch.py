import json, numpy as np, cv2
from crosscheck import to_floor
from rooms import mask
calib = json.load(open('data/calib_final.json'))
det = dict(np.load('data/clip/dets.npz'))
rho = calib['cam2']['rho']
fl = {}
for cam in ('cam1', 'cam2'):
    d = det[cam]
    xy = to_floor(d[:, 1:3], calib[cam])
    fl[cam] = np.c_[d[:, 0], xy, d[:, 3:]]
    print(cam, 'floor x range %.1f..%.1f  y range %.1f..%.1f (tile units)' % (xy[:, 0].min(), xy[:, 0].max(), xy[:, 1].min(), xy[:, 1].max()))
times = np.unique(np.r_[fl['cam1'][:, 0], fl['cam2'][:, 0]])
best = None
for sx in (1, -1):
    for sy in (1, -1):
        A = np.diag([sx, sy])
        cand = []
        for t in times:
            a = fl['cam1'][np.isclose(fl['cam1'][:, 0], t), 1:3]
            b = fl['cam2'][np.isclose(fl['cam2'][:, 0], t), 1:3]
            for p in a:
                for q in b:
                    cand.append(q - A @ p)
        cand = np.array(cand)
        if len(cand) == 0:
            continue
        # mode of translations: count neighbours within 0.6 tile
        from scipy.spatial import cKDTree
        tree = cKDTree(cand)
        cnt = np.array([len(tree.query_ball_point(c, 0.6)) for c in cand])
        i = int(np.argmax(cnt))
        tr = cand[tree.query_ball_point(cand[i], 0.6)].mean(0)
        if best is None or cnt[i] > best[0]:
            best = (cnt[i], A, tr, len(cand))
cnt, A, tr, n = best
print('best flip %s: translation (%.3f, %.3f) tiles, support %d of %d candidate pairs' % (np.diag(A), tr[0], tr[1], cnt, n))
print('  as lattice steps: X %.3f short sides, Y %.3f long sides (whole numbers expected)' % (tr[0], tr[1] / rho))
# residuals of matched people with the continuous translation and with the snapped lattice translation
snap = np.array([np.round(tr[0]), np.round(tr[1] / rho) * rho])
for name, T in (('fitted', tr), ('snapped to lattice', snap)):
    res = []
    for t in times:
        a = fl['cam1'][np.isclose(fl['cam1'][:, 0], t), 1:3]
        b = fl['cam2'][np.isclose(fl['cam2'][:, 0], t), 1:3]
        if len(a) == 0 or len(b) == 0:
            continue
        P = (A @ a.T).T + T
        D = np.linalg.norm(P[:, None, :] - b[None, :, :], axis=2)
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(D)
        res += [D[i, j] for i, j in zip(r, c) if D[i, j] < 2.0]
    res = np.array(res)
    print('  %-20s matched %d: distance median %.2f, p90 %.2f tiles' % (name, len(res), np.median(res), np.percentile(res, 90)))
json.dump({'A': A.tolist(), 'T': tr.tolist()}, open('data/cam1_to_cam2.json', 'w'))
