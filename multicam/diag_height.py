import json, numpy as np
from person3d import Camera, place
from fusion2 import REG, filter_people
calib = json.load(open('data/calib_final.json'))
cams = {c: Camera(c, calib) for c in ('cam1', 'cam2')}
z = dict(np.load('data/clip/dets25.npz'))
dets = {c: z[c] for c in ('cam1', 'cam2')}
P = place(cams, {'rotation_deg': 0, 'T_m': [0, 0]}, dets)     # own frames
for cam in ('cam1', 'cam2'):
    c = cams[cam]
    v = P[cam]['vis'] & np.isfinite(P[cam]['h'])
    xy = P[cam]['xy'][v]; h = P[cam]['h'][v]
    dist = np.linalg.norm(xy - c.C[:2] * 0.26, axis=1)
    foot_y = dets[cam][v, 7]; head_y = dets[cam][v, 9]
    print(cam, 'foot-visible detections', v.sum())
    for lo, hi in ((0, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 8), (8, 12)):
        m = (dist >= lo) & (dist < hi)
        if m.sum() > 20:
            print('   dist %2d-%2d m: n=%4d  height median %.2f  p10 %.2f p90 %.2f   foot_y median %4.0f'
                  % (lo, hi, m.sum(), np.median(h[m]), np.percentile(h[m], 10), np.percentile(h[m], 90), np.median(foot_y[m])))
    # also by image row of the foot
    for lo, hi in ((0, 600), (600, 800), (800, 1000), (1000, 1200), (1200, 1440)):
        m = (foot_y >= lo) & (foot_y < hi)
        if m.sum() > 20:
            print('   foot row %4d-%4d: n=%4d height median %.2f' % (lo, hi, m.sum(), np.median(h[m])))
