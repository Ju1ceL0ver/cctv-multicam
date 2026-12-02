"""Joint time shift + rigid transform, chosen by residual (not pair count)."""
import json, numpy as np
from refine_reg import correspondences, kabsch, trk
reg0 = json.load(open('data/cam1_to_cam2.json'))
A0, T0 = np.eye(2), np.array(reg0['T_m'])
rows = []
for shift in np.arange(-1.0, 1.61, 0.2):
    R, t = A0, T0
    ok = True
    for it in range(5):
        P1, P2, ids = correspondences(R, t, shift, gate=0.7 if it < 2 else 0.5)
        if P1 is None or len(np.unique(ids)) < 10:
            ok = False; break
        d = np.linalg.norm((R @ P1.T).T + t - P2, axis=1)
        keep = d <= np.percentile(d, 80)
        R, t = kabsch(P1[keep], P2[keep])
    if not ok:
        continue
    d = np.linalg.norm((R @ P1.T).T + t - P2, axis=1)
    ang = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    # also the residual if we force rotation 0 with the best translation for these same pairs
    t0 = np.median(P2 - P1, axis=0)
    d0 = np.linalg.norm(P1 + t0 - P2, axis=1)
    rows.append((np.median(d), shift, ang, t, len(np.unique(ids)), np.median(d0), t0))
    print('shift %+.1f: angle %+.2f T=(%.2f,%.2f) pairs %3d median %.3f p90 %.3f | rot0 T=(%.2f,%.2f) median %.3f'
          % (shift, ang, t[0], t[1], len(np.unique(ids)), np.median(d), np.percentile(d, 90), t0[0], t0[1], np.median(d0)))
rows.sort(key=lambda r: r[0])
print('best by residual:', 'shift %+.1f angle %+.2f' % (rows[0][1], rows[0][2]))
