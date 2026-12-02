"""Frame offset between two detection sets of the same footage: shift maximising matched IoU."""
import sys, json, numpy as np
from imtrack import iou_matrix
S = dict(np.load(sys.argv[1])); D = dict(np.load(sys.argv[2]))
for cam in ('cam1', 'cam2'):
    s, d = S[cam], D[cam]
    fs, fd = np.round(s[:, 0] * 25).astype(int), np.round(d[:, 0] * 25).astype(int)
    by_s = {f: s[fs == f, 1:5] for f in np.unique(fs)}
    best = []
    import os
    R = int(os.environ.get('RANGE', '120')); STEP = int(os.environ.get('STEP', '1'))
    C0 = int(os.environ.get('CENTER_' + cam, '0'))
    for off in range(C0 - R, C0 + R + 1, STEP):
        score, n = 0.0, 0
        for f in np.unique(fd)[::int(os.environ.get('EVERY', '10'))]:
            a = by_s.get(f + off)
            if a is None:
                continue
            b = d[fd == f, 1:5]
            M = iou_matrix(b, a)
            score += M.max(1).sum(); n += len(b)
        best.append((score / max(n, 1), off))
    best.sort(reverse=True)
    print(cam, 'best offsets (mean best IoU, student_frame = teacher_frame + off):', [(round(v, 3), o) for v, o in best[:4]])
