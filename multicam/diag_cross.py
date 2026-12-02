import json, numpy as np
from person3d import Camera
from fusion2 import build, REG
calib = json.load(open('data/calib_final.json'))
cams = {c: Camera(c, calib) for c in ('cam1', 'cam2')}
z = dict(np.load('data/clip/dets25.npz'))
per_cam, stats = build(cams, {c: z[c] for c in ('cam1', 'cam2')}, {c: z[c + '_feat'] for c in ('cam1', 'cam2')})
print(stats)
for c in ('cam1', 'cam2'):
    print(c, 'heights', np.round(sorted([t['h'] for t in per_cam[c] if np.isfinite(t['h'])]), 2))
rows = []
for a in per_cam['cam1']:
    for b in per_cam['cam2']:
        ta, tb = np.round(a['t'], 2), np.round(b['t'], 2)
        common, ia, ib = np.intersect1d(ta, tb, return_indices=True)
        if len(common) < 25:
            continue
        off = b['xy'][ib] - a['xy'][ia]
        rows.append((np.median(np.linalg.norm(off, axis=1)), len(common), *np.median(off, 0), np.std(off[:, 0]), np.std(off[:, 1]),
                     np.median(a['xy'][ia], 0), np.median(b['xy'][ib], 0)))
rows.sort(key=lambda r: r[0])
print('cam1-track x cam2-track pairs overlapping >= 1 s, sorted by distance (common frame, T=%s):' % REG['T_m'])
for r in rows[:15]:
    print('  dist %.2f m  n=%4d  offset (cam2-cam1) = (%+.2f, %+.2f) sd (%.2f, %.2f)  at cam1 (%.1f,%.1f) cam2 (%.1f,%.1f)'
          % (r[0], r[1], r[2], r[3], r[4], r[5], *r[6], *r[7]))
