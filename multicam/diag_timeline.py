import json, numpy as np
from collections import Counter
from person3d import Camera
from fusion2 import build, fuse, overlap, app_dist, time_overlap
calib = json.load(open('data/calib_final.json'))
cams = {c: Camera(c, calib) for c in ('cam1', 'cam2')}
z = dict(np.load('data/clip/dets25.npz'))
dets = {c: z[c] for c in ('cam1', 'cam2')}
per_cam, _ = build(cams, dets, {c: z[c + '_feat'] for c in ('cam1', 'cam2')})
segs, people, _ = fuse(per_cam)
items = per_cam['cam1'] + per_cam['cam2']
gt = json.load(open('data/clip/gt_identity.json'))
owner = {s: pid for pid, p in enumerate(people) for s in p['segments']}
item_pid = {}
for si, s in enumerate(segs):
    for m in s['members']:
        item_pid[m] = owner[si]
rows = []
for n, it in enumerate(items):
    lab = Counter(gt[it['cam']].get(str(int(i)), '?') for i in it['det']); lab.pop('?', None)
    g = lab.most_common(1)[0][0] if lab else '?'
    rows.append((g, it['t'][0], n))
for g in 'ABCD':
    print('=== %s' % g)
    for gg, t0, n in sorted(r for r in rows if r[0] == g):
        it = items[n]
        print('   item %2d %s %5.1f-%5.1f s  id P%-2d  h=%s  start (%.1f,%.1f) end (%.1f,%.1f)'
              % (n, it['cam'], it['t'][0], it['t'][-1], item_pid[n], '%.2f' % it['h'] if np.isfinite(it['h']) else ' -  ',
                 *it['xy'][0], *it['xy'][-1]))
    # cross-camera pairs of this person that overlap in time but did not merge
    mine = [n for gg, t0, n in rows if gg == g]
    for i in mine:
        for j in mine:
            if i < j and items[i]['cam'] != items[j]['cam'] and item_pid[i] != item_pid[j] and time_overlap(items[i], items[j]) > 0.5:
                d = overlap(items[i], items[j])
                print('     MISSED cross %2d x %2d: overlap %.1fs dist %s app %.2f' % (i, j, time_overlap(items[i], items[j]),
                      '%.2f' % d if d is not None else '-', app_dist(items[i]['app'], items[j]['app'])))
