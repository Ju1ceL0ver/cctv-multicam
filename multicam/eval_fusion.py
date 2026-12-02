import json, numpy as np
from person3d import Camera
from fusion2 import build, fuse
from eval_ids import evaluate
calib = json.load(open('data/calib_final.json'))
cams = {c: Camera(c, calib) for c in ('cam1', 'cam2')}
z = dict(np.load('data/clip/dets25.npz'))
dets = {c: z[c] for c in ('cam1', 'cam2')}
per_cam, _ = build(cams, dets, {c: z[c + '_feat'] for c in ('cam1', 'cam2')})
segs, people, _ = fuse(per_cam)
items = per_cam['cam1'] + per_cam['cam2']
owner = {s: pid for pid, p in enumerate(people) for s in p['segments']}
label = {'cam1': {}, 'cam2': {}}
for si, s in enumerate(segs):
    for m in s['members']:
        for di in items[m]['det']:
            label[items[m]['cam']][int(di)] = owner[si]
print('people:', len(people))
evaluate(label)
