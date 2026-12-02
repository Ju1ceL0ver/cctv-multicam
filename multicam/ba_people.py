"""Re-solve cam1's pose in cam2's floor frame, using people as calibration targets.

cam2 is held fixed (its floor mapping comes from the tile lattice). Unknowns:
cam1 rotation + translation, one height per real person (constant over the clip),
and each sampled instant's floor position of that person. Observations: head
pixel on both cameras always; foot pixel on a camera only where the feet are
visible there. Robust (Huber) loss, so a raised hand or a clipped box does not
drag the solution. The gauge (metric scale, floor frame) is cam2's."""
import cv2, json, numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from person3d import Camera, place
from topview import UNIT

calib = json.load(open('data/calib_final.json'))
cams = {c: Camera(c, calib) for c in ('cam1', 'cam2')}
z = dict(np.load('data/clip/dets25.npz'))
dets = {c: z[c] for c in ('cam1', 'cam2')}
gt = json.load(open('data/clip/gt_identity.json'))
P = place(cams, {'rotation_deg': 0, 'T_m': [0, 0]}, dets)
K = cams['cam2'].K; dist = cams['cam2'].dist

idx = {}
for cam in ('cam1', 'cam2'):
    for k, g in gt[cam].items():
        if g == 'D':
            continue
        idx.setdefault(cam, {}).setdefault((round(float(dets[cam][int(k), 0]), 2), g), []).append(int(k))
obs = []
for key, k1 in idx['cam1'].items():
    k2 = idx['cam2'].get(key)
    if not k2 or len(k1) != 1 or len(k2) != 1:
        continue
    if abs((key[0] * 5) - round(key[0] * 5)) > 1e-6:       # 5 Hz sampling
        continue
    obs.append((key[0], key[1], k1[0], k2[0]))
people = sorted({o[1] for o in obs})
print('instants %d, people %s' % (len(obs), people))

def pix(cam, k):
    d = dets[cam][k]
    return d[6:8], d[8:10], bool(P[cam]['vis'][k])

# initial floor positions from cam2 (own frame, tile units); heights from cam2 where measured
X0 = []
for t, g, a, b in obs:
    xy = P['cam2']['xy'][b] / UNIT
    X0.append(xy if np.all(np.isfinite(xy)) else np.array([4.0, 10.0]))
X0 = np.array(X0)
h0 = []
for g in people:
    hs = [P['cam2']['h'][b] for t, gg, a, b in obs if gg == g and np.isfinite(P['cam2']['h'][b])]
    h0.append(np.median(hs) / UNIT if hs else 1.72 / UNIT)
h0 = np.array(h0)
print('initial heights from cam2 (m):', dict(zip(people, np.round(h0 * UNIT, 2))))

# initial cam1 pose: PnP from cam1 head pixels <-> (X, Y, h) and visible feet <-> (X, Y, 0)
obj, img = [], []
for i, (t, g, a, b) in enumerate(obs):
    foot, head, vis = pix('cam1', a)
    hg = h0[people.index(g)]
    if not P['cam2']['vis'][b]:
        continue
    obj.append([*X0[i], hg]); img.append(head)
    if vis:
        obj.append([*X0[i], 0.0]); img.append(foot)
obj = np.array(obj, np.float64); img = np.array(img, np.float64)
ok, rv, tv, inl = cv2.solvePnPRansac(obj, img, K, dist, reprojectionError=25.0, iterationsCount=2000)
print('PnP init: %d points, %d inliers' % (len(obj), 0 if inl is None else len(inl)))

nO = len(obs); nP = len(people)
def unpack(x):
    return x[:3], x[3:6], x[6:6 + nP], x[6 + nP:].reshape(nO, 2)

R2v = cv2.Rodrigues(cams['cam2'].R)[0]; t2 = cams['cam2'].t

def residuals(x):
    rv1, tv1, hs, X = unpack(x)
    res = []
    for i, (t, g, a, b) in enumerate(obs):
        hg = hs[people.index(g)]
        pts = np.array([[*X[i], 0.0], [*X[i], hg]])
        for cam, k, rv_, tv_ in (('cam1', a, rv1, tv1), ('cam2', b, R2v, t2)):
            foot, head, vis = pix(cam, k)
            pr = cv2.projectPoints(pts, rv_, tv_, K, dist)[0].reshape(2, 2)
            fr = (pr[0] - foot) if vis else np.zeros(2)
            res += [*fr, *(pr[1] - head)]
    return np.array(res)

x0 = np.r_[rv.ravel(), tv.ravel(), h0, X0.ravel()]
S = lil_matrix((nO * 8, len(x0)), dtype=int)
for i in range(nO):
    r = i * 8
    S[r:r + 4, 0:6] = 1
    S[r:r + 8, 6:6 + nP] = 1
    S[r:r + 8, 6 + nP + 2 * i:6 + nP + 2 * i + 2] = 1
r0 = residuals(x0)
print('initial residual px: median %.1f p90 %.1f' % (np.median(np.abs(r0[r0 != 0])), np.percentile(np.abs(r0[r0 != 0]), 90)))
sol = least_squares(residuals, x0, jac_sparsity=S, loss='huber', f_scale=6.0, x_scale='jac', max_nfev=200)
rv1, tv1, hs, X = unpack(sol.x)
r = sol.fun.reshape(nO, 8)
cam1_res = np.linalg.norm(r[:, [0, 1]], axis=1); cam1_head = np.linalg.norm(r[:, [2, 3]], axis=1)
cam2_foot = np.linalg.norm(r[:, [4, 5]], axis=1); cam2_head = np.linalg.norm(r[:, [6, 7]], axis=1)
print('solved: cost %.0f -> %.0f' % (0.5 * np.sum(r0 ** 2), sol.cost))
for name, v in (('cam1 foot', cam1_res[cam1_res > 0]), ('cam1 head', cam1_head), ('cam2 foot', cam2_foot[cam2_foot > 0]), ('cam2 head', cam2_head)):
    print('   %-10s residual px median %.1f p90 %.1f (n=%d)' % (name, np.median(v), np.percentile(v, 90), len(v)))
print('heights (m):', dict(zip(people, np.round(hs * UNIT, 3))))
R1, _ = cv2.Rodrigues(rv1); C1 = -R1.T @ tv1
R1o = cams['cam1'].R; C1o = cams['cam1'].C
print('cam1 centre in cam2 frame (m): (%.2f, %.2f) height %.2f   [old calib, own frame: height %.2f]'
      % (C1[0] * UNIT, C1[1] * UNIT, C1[2] * UNIT, C1o[2] * UNIT))
fwd = R1.T @ np.array([0, 0, 1]); fwd_o = R1o.T @ np.array([0, 0, 1])
print('cam1 pitch below horizon: new %.1f deg, old %.1f deg; yaw of view on floor: new %.1f deg'
      % (np.degrees(np.arcsin(-fwd[2])), np.degrees(np.arcsin(-fwd_o[2])), np.degrees(np.arctan2(fwd[0], fwd[1]))))
C2 = cams['cam2'].C; f2 = cams['cam2'].R.T @ np.array([0, 0, 1])
print('cam2 centre (m): (%.2f, %.2f) height %.2f, pitch %.1f deg, yaw %.1f deg'
      % (C2[0] * UNIT, C2[1] * UNIT, C2[2] * UNIT, np.degrees(np.arcsin(-f2[2])), np.degrees(np.arctan2(f2[0], f2[1]))))
new = dict(calib)
new['cam1'] = dict(calib['cam1'], rvec=rv1.tolist(), tvec=tv1.tolist(), frame='cam2', method='people BA, clip 15:52:36')
new['cam2'] = dict(calib['cam2'], frame='cam2')
json.dump(new, open('data/calib_people.json', 'w'), indent=1)
