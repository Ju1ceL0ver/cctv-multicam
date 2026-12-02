import json, numpy as np
from register import link
from crosscheck import to_floor
from topview import UNIT

calib = json.load(open('data/calib_final.json'))
det = dict(np.load('data/hour_dets.npz'))
trk = {}
for cam in ('cam1', 'cam2'):
    d = det[cam]
    trk[cam] = link(d[:, 0], to_floor(d[:, 1:3], calib[cam]) * UNIT)
idx2 = [{round(t, 2): i for i, t in enumerate(b[:, 0])} for b in trk['cam2']]
span2 = [(b[0, 0], b[-1, 0]) for b in trk['cam2']]


def pairs_for(A, min_move=1.0):
    out = []
    for a in trk['cam1']:
        if np.linalg.norm(a[:, 1:].max(0) - a[:, 1:].min(0)) < min_move:
            continue
        for b, ib, (b0, b1) in zip(trk['cam2'], idx2, span2):
            if b1 < a[0, 0] or b0 > a[-1, 0]:
                continue
            ia = [(i, ib[round(t, 2)]) for i, t in enumerate(a[:, 0]) if round(t, 2) in ib]
            if len(ia) < 10:
                continue
            pa = a[[i for i, _ in ia], 1:]; pb = b[[j for _, j in ia], 1:]
            if np.linalg.norm(pa.max(0) - pa.min(0)) < min_move:      # must move during the overlap itself
                continue
            o = pb - (A @ pa.T).T
            if np.median(np.linalg.norm(o - np.median(o, 0), axis=1)) < 0.35:
                out.append((np.median(o, 0), len(ia), pa, pb))
    return out


summary = {}
for rot in (0, 180):
    A = np.eye(2) if rot == 0 else -np.eye(2)
    offs = pairs_for(A)
    if not offs:
        print('rotation', rot, 'no moving pairs'); continue
    O = np.array([o[0] for o in offs]); w = np.array([o[1] for o in offs])
    best = None
    for o in O:
        near = np.linalg.norm(O - o, axis=1) < 0.5
        if best is None or w[near].sum() > best[0]:
            best = (w[near].sum(), np.average(O[near], axis=0, weights=w[near]), near)
    sc, T, near = best
    d = np.concatenate([np.linalg.norm(offs[k][3] - ((A @ offs[k][2].T).T + T), axis=1) for k in np.nonzero(near)[0]])
    summary[rot] = (sc, T, int(near.sum()), len(offs), d)
    print('rotation %3d: %d moving time-consistent pairs; best offset (%.2f, %.2f) m by %d pairs / %d frames; '
          'same-person distance median %.2f m p90 %.2f m'
          % (rot, len(offs), T[0], T[1], near.sum(), sc, np.median(d), np.percentile(d, 90)))
rot = max(summary, key=lambda r: summary[r][0])
other = [r for r in summary if r != rot]
ratio = summary[rot][0] / max(1, summary[other[0]][0]) if other else float('inf')
print('chosen rotation %d; support ratio vs alternative %.1fx' % (rot, ratio))
json.dump({'rotation_deg': rot, 'T_m': list(map(float, summary[rot][1])),
           'support_pairs': summary[rot][2], 'support_frames': int(summary[rot][0]), 'ratio_vs_alternative': ratio},
          open('data/cam1_to_cam2.json', 'w'), indent=1)
