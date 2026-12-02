import json, numpy as np
from collections import Counter
from imtrack import track_camera
gt = json.load(open('data/clip/gt_identity.json'))
z = dict(np.load('data/clip/dets25.npz'))
for cam in ('cam1', 'cam2'):
    d, f = z[cam], z[cam + '_feat']
    trs = track_camera(d, f)
    g = gt[cam]
    per = {}
    swaps = 0
    for k, tr in enumerate(trs):
        labels = Counter(g.get(str(int(i)), '?') for i in tr)
        labels.pop('?', None)
        if not labels:
            continue
        tot = sum(labels.values()); maj, mv = labels.most_common(1)[0]
        if tot - mv > 0.05 * tot and tot - mv >= 10:
            swaps += 1
        per.setdefault(maj, []).append(mv)
    print(cam, 'tracks', len(trs), '| impure tracks (mix people):', swaps)
    for p in sorted(per):
        tot = sum(1 for v in g.values() if v == p)
        print('   %s: %2d tracks, longest covers %.2f of its detections' % (p, len(per[p]), max(per[p]) / tot))
