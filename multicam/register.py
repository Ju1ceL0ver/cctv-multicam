"""cam1 floor frame -> cam2 floor frame from people, using whole tracks.

Both frames are right-handed with the long tile side along Y, so the rotation is
0 or 180 degrees. Detections are linked into short tracks per camera; for a
track pair seen at the same time by both cameras, the offset between them must
stay constant if it is the same person. The translation is the one that the
most time-consistent track pairs agree on."""
import json, numpy as np
from scipy.optimize import linear_sum_assignment
from crosscheck import to_floor
from topview import UNIT


def link(t, xy, gate=0.7):
    tracks, active = [], []
    for tt in np.unique(t):
        idx = np.nonzero(np.isclose(t, tt))[0]
        pts = xy[idx]
        if active:
            last = np.array([tracks[a][-1][1:] for a in active])
            D = np.linalg.norm(last[:, None] - pts[None], axis=2)
            r, c = linear_sum_assignment(D)
            used = set()
            new_active = []
            for i, j in zip(r, c):
                if D[i, j] < gate and tt - tracks[active[i]][-1][0] < 0.5:
                    tracks[active[i]].append((tt, *pts[j])); used.add(j); new_active.append(active[i])
            for j in range(len(pts)):
                if j not in used:
                    tracks.append([(tt, *pts[j])]); new_active.append(len(tracks) - 1)
            active = [a for a in new_active if tt - tracks[a][-1][0] < 0.5]
        else:
            for j in range(len(pts)):
                tracks.append([(tt, *pts[j])]); active.append(len(tracks) - 1)
    return [np.array(tr) for tr in tracks if len(tr) >= 5]


if __name__ == '__main__':
    calib = json.load(open('data/calib_final.json'))
    det = dict(np.load('data/clip/dets.npz'))
    trk = {}
    for cam in ('cam1', 'cam2'):
        d = det[cam]
        xy = to_floor(d[:, 1:3], calib[cam]) * UNIT
        trk[cam] = link(d[:, 0], xy)
        print(cam, len(trk[cam]), 'tracks (>=1 s)')
    results = []
    for rot in (0, 180):
        A = np.eye(2) if rot == 0 else -np.eye(2)
        offs = []
        for a in trk['cam1']:
            for b in trk['cam2']:
                common = np.intersect1d(np.round(a[:, 0], 2), np.round(b[:, 0], 2))
                if len(common) < 5:
                    continue
                pa = np.array([a[np.isclose(a[:, 0], c), 1:][0] for c in common])
                pb = np.array([b[np.isclose(b[:, 0], c), 1:][0] for c in common])
                o = pb - (A @ pa.T).T
                spread = np.linalg.norm(o - o.mean(0), axis=1).mean()
                if spread < 0.45:
                    offs.append((o.mean(0), len(common), spread))
        if not offs:
            continue
        O = np.array([o[0] for o in offs]); wts = np.array([o[1] for o in offs])
        best = None
        for o in O:
            near = np.linalg.norm(O - o, axis=1) < 0.6
            score = wts[near].sum()
            if best is None or score > best[0]:
                best = (score, (O[near] * wts[near, None]).sum(0) / wts[near].sum(), near.sum())
        results.append((best[0], rot, best[1], best[2], len(offs)))
        print('rotation %3d: %d consistent track pairs; best offset (%.2f, %.2f) m supported by %d pairs / %d frames'
              % (rot, len(offs), best[1][0], best[1][1], best[2], best[0]))
    results.sort(key=lambda r: -r[0])
    score, rot, T, n, _ = results[0]
    json.dump({'rotation_deg': rot, 'T_m': list(map(float, T))}, open('data/cam1_to_cam2.json', 'w'))
    A = np.eye(2) if rot == 0 else -np.eye(2)
    res = []
    for a in trk['cam1']:
        for b in trk['cam2']:
            common = np.intersect1d(np.round(a[:, 0], 2), np.round(b[:, 0], 2))
            if len(common) < 5: continue
            pa = np.array([a[np.isclose(a[:, 0], c), 1:][0] for c in common])
            pb = np.array([b[np.isclose(b[:, 0], c), 1:][0] for c in common])
            dist = np.linalg.norm(pb - ((A @ pa.T).T + T), axis=1)
            if np.median(dist) < 0.8:
                res += list(dist)
    res = np.array(res)
    print('chosen: rotation %d, T=(%.2f, %.2f) m -> same-person distance between cameras: median %.2f m, p90 %.2f m over %d points'
          % (rot, T[0], T[1], np.median(res), np.percentile(res, 90), len(res)))
