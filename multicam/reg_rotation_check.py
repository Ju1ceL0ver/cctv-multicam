import json, numpy as np
from person3d import Camera, place
calib = json.load(open('data/calib_final.json'))
cams = {c: Camera(c, calib) for c in ('cam1', 'cam2')}
z = dict(np.load('data/clip/dets25.npz'))
dets = {c: z[c] for c in ('cam1', 'cam2')}
P = place(cams, {'rotation_deg': 0, 'T_m': [0.0, 0.0]}, dets)
exec(open('reg_appearance.py').read().split("V = np.array")[0].split("votes = []")[0])
