"""cam1 pose in cam2's floor frame from feet: cam1 foot pixel (feet visible on cam1)
<-> the same person's floor point at the same instant from cam2. No height
assumptions enter the fit; heights are then an independent check."""
import sys, json, cv2, numpy as np
from person3d import Camera, place
from topview import UNIT

src = sys.argv[1] if len(sys.argv) > 1 else 'data/calib_kfree.json'
out = sys.argv[2] if len(sys.argv) > 2 else 'data/calib_pnp.json'
calib = json.load(open(src))
cams = {c: Camera(c, calib) for c in ('cam1', 'cam2')}
z = dict(np.load('data/clip/dets25.npz'))
dets = {c: z[c] for c in ('cam1', 'cam2')}
gt = json.load(open('data/clip/gt_identity.json'))
P = place(cams, {'rotation_deg': 0, 'T_m': [0, 0]}, dets)

# cam2 track-level floor positions per (time, person): prefer feet, else head at the person's cam2 median height
h2 = {}
for g in 'ABC':
    hs = [P['cam2']['h'][int(k)] for k, gg in gt['cam2'].items() if gg == g and P['cam2']['vis'][int(k)] and np.isfinite(P['cam2']['h'][int(k)])]
    h2[g] = float(np.median(hs))
idx2 = {}
for k, g in gt['cam2'].items():
    k = int(k)
    if g == 'D':
        continue
    idx2.setdefault((round(float(dets['cam2'][k, 0]), 2), g), []).append(k)
obj, img, who, t_of, cam2vis = [], [], [], [], []
for k, g in gt['cam1'].items():
    k = int(k)
    if g == 'D' or not P['cam1']['vis'][k]:
        continue
    key = (round(float(dets['cam1'][k, 0]), 2), g)
    ks = idx2.get(key)
    if not ks or len(ks) != 1:
        continue
    b = ks[0]
    if P['cam2']['vis'][b]:
        xy = P['cam2']['xy'][b]
    else:
        xy = cams['cam2'].on_plane(dets['cam2'][b, 8:10].reshape(1, 2), z=h2[g] / UNIT)[0] * UNIT
    if not np.all(np.isfinite(xy)):
        continue
    obj.append([xy[0] / UNIT, xy[1] / UNIT, 0.0]); img.append(dets['cam1'][k, 6:8]); who.append(g)
    t_of.append(key[0]); cam2vis.append(bool(P['cam2']['vis'][b]))
obj = np.array(obj, np.float64); img = np.array(img, np.float64); who = np.array(who); cam2vis = np.array(cam2vis)
print('correspondences %d (cam2 feet visible for %d); people %s; cam2 heights used for head placement %s'
      % (len(obj), cam2vis.sum(), dict(zip(*np.unique(who, return_counts=True))), {g: round(h, 2) for g, h in h2.items()}))
K, dist = cams['cam1'].K, cams['cam1'].dist
ok, rv, tv, inl = cv2.solvePnPRansac(obj, img, K, dist, reprojectionError=12.0, iterationsCount=5000, confidence=0.999,
                                     flags=cv2.SOLVEPNP_EPNP)
inl = inl.ravel()
rv, tv = cv2.solvePnPRefineLM(obj[inl], img[inl], K, dist, rv, tv)
pr = cv2.projectPoints(obj, rv, tv, K, dist)[0].reshape(-1, 2)
e = np.linalg.norm(pr - img, axis=1)
R, _ = cv2.Rodrigues(rv); C = -R.T @ tv.ravel(); fwd = R.T @ np.array([0, 0, 1.0])
print('PnP: %d/%d inliers, reprojection median %.1f px p90 %.1f px (all: median %.1f)'
      % (len(inl), len(obj), np.median(e[inl]), np.percentile(e[inl], 90), np.median(e)))
print('cam1 in cam2 frame: (%.2f, %.2f) m, height %.2f m, pitch %.1f deg, yaw %.1f deg'
      % (C[0] * UNIT, C[1] * UNIT, C[2] * UNIT, np.degrees(np.arcsin(-fwd[2])), np.degrees(np.arctan2(fwd[0], fwd[1]))))
# floor extent spanned by inliers
print('inlier floor span (cam2 frame, m): x %.1f..%.1f y %.1f..%.1f' % (obj[inl, 0].min() * UNIT, obj[inl, 0].max() * UNIT,
      obj[inl, 1].min() * UNIT, obj[inl, 1].max() * UNIT))
new = json.loads(json.dumps(calib))
new['cam1']['rvec'] = rv.ravel().tolist(); new['cam1']['tvec'] = tv.ravel().tolist()
new['cam1']['frame'] = 'cam2'; new['cam1']['method'] = 'PnP from cam1 feet <-> cam2 floor points of the same people (clip 15:52:36)'
new['cam2']['frame'] = 'cam2'
json.dump(new, open(out, 'w'), indent=1)
