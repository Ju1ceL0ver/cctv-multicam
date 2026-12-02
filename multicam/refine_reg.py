"""Refine cam1 -> cam2 floor registration on a full hour: rigid transform
(small rotation + translation) and a time offset, from people seen by both
cameras at once. Reports how far apart the same person lands on the two
cameras after registration -- the number cross-camera stitching lives on."""
import json, numpy as np
from register import link
from crosscheck import to_floor
from topview import UNIT

calib = json.load(open('data/calib_final.json'))
reg0 = json.load(open('data/cam1_to_cam2.json'))
det = dict(np.load('data/hour_dets.npz'))
trk = {c: link(det[c][:, 0], to_floor(det[c][:, 1:3], calib[c]) * UNIT) for c in ('cam1', 'cam2')}
print('tracks: cam1 %d, cam2 %d' % (len(trk['cam1']), len(trk['cam2'])))


def moving(tr, m=0.8):
    return np.linalg.norm(tr[:, 1:].max(0) - tr[:, 1:].min(0)) >= m


def correspondences(A, T, shift, gate=0.7):
    """Point pairs from time-overlapping, moving track pairs whose offset stays put."""
    idx2 = [{round(t, 1): i for i, t in enumerate(b[:, 0])} for b in trk['cam2']]
    P1, P2, pair_id = [], [], []
    pid = 0
    for a in trk['cam1']:
        if not moving(a):
            continue
        ta = np.round(a[:, 0] + shift, 1)
        pa_all = (A @ a[:, 1:].T).T + T
        for b, ib in zip(trk['cam2'], idx2):
            if b[-1, 0] < ta[0] - 0.1 or b[0, 0] > ta[-1] + 0.1:
                continue
            m = [(i, ib[t]) for i, t in enumerate(ta) if t in ib]
            if len(m) < 8:
                continue
            ia, jb = zip(*m)
            pa, pb = pa_all[list(ia)], b[list(jb), 1:]
            d = np.linalg.norm(pa - pb, axis=1)
            if np.median(d) < gate and np.linalg.norm(pb.max(0) - pb.min(0)) >= 0.8:
                P1.append(a[list(ia), 1:]); P2.append(pb); pair_id += [pid] * len(m); pid += 1
    if not P1:
        return None, None, None
    return np.concatenate(P1), np.concatenate(P2), np.array(pair_id)


def kabsch(P, Q):
    mp, mq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
    D = np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, mq - R @ mp


A = np.eye(2) if reg0['rotation_deg'] == 0 else -np.eye(2)
T = np.array(reg0['T_m'])
print('start: rot %d T=(%.2f, %.2f)' % (reg0['rotation_deg'], *T))

# time offset scan with the starting transform
best_shift = None
for shift in np.arange(-2.0, 2.01, 0.2):
    P1, P2, ids = correspondences(A, T, shift, gate=0.8)
    if P1 is None:
        continue
    d = np.linalg.norm((A @ P1.T).T + T - P2, axis=1)
    n_pairs = len(np.unique(ids))
    print('  shift %+.1fs: %3d track pairs, %5d points, median %.3f m' % (shift, n_pairs, len(d), np.median(d)))
    key = (n_pairs, -np.median(d))
    if best_shift is None or key > best_shift[0]:
        best_shift = (key, shift)
shift = best_shift[1]
print('chosen time shift %+.1f s (cam2 time = cam1 time + shift)' % shift)

R, t = A, T
for it in range(6):
    P1, P2, ids = correspondences(R, t, shift, gate=0.7 if it < 2 else 0.5)
    # robust: refit on points whose residual is below the 80th percentile
    d = np.linalg.norm((R @ P1.T).T + t - P2, axis=1)
    keep = d <= np.percentile(d, 80)
    R, t = kabsch(P1[keep], P2[keep])
    d = np.linalg.norm((R @ P1.T).T + t - P2, axis=1)
    ang = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    print('iter %d: angle %+.2f deg, T=(%.2f, %.2f), %d pairs/%d pts, residual median %.3f p90 %.3f m'
          % (it, ang, t[0], t[1], len(np.unique(ids)), len(d), np.median(d), np.percentile(d, 90)))

# per-pair consistency: a real person pair has a small, constant offset
per = [np.median(d[ids == k]) for k in np.unique(ids)]
print('per-track-pair median distance: p50 %.2f p90 %.2f max %.2f m' % (np.percentile(per, 50), np.percentile(per, 90), max(per)))
json.dump({'R': R.tolist(), 'T_m': t.tolist(), 'angle_deg': float(ang), 'time_shift_s': float(shift),
           'pairs': int(len(np.unique(ids))), 'points': int(len(d)),
           'residual_median_m': float(np.median(d)), 'residual_p90_m': float(np.percentile(d, 90)),
           'source': 'hour_dets 15:00-16:00 2026-09-17'},
          open('data/cam1_to_cam2_refined.json', 'w'), indent=1)
