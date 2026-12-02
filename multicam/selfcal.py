"""Self-calibration: floor seams + verticals, searched over an explicit camera
parameterisation (f, k1, yaw, pitch, roll, height, grid offset).

Stage 1 (directions only, scale-free): back-projected seam directions must be
parallel to the tile axes and vertical edges must meet the vertical vanishing
point. Stage 2: camera height and grid phase from the modulo residual. Stage 3:
joint robust least squares, widening from the seed area to the whole floor."""
import cv2, json, numpy as np
from scipy.optimize import least_squares
from rooms import mask
from lines import segments
from wrapfit import ridges, W, H
from manhattan import rot
from grow import MANUAL_SEED

C0 = np.array([W / 2.0, H / 2.0])


def model(x):
    f, k1, k2, yaw, pitch, roll, cx, cy, h = x
    K = np.array([[f, 0, C0[0]], [0, f, C0[1]], [0, 0, 1]])
    R = rot(yaw, pitch, roll)                      # world -> camera, world Z up
    Cw = np.array([cx, cy, h])
    tv = -R @ Cw
    return K, np.array([k1, k2, 0, 0, 0]), R, tv, Cw


def backproject(px, K, dist, R, Cw):
    n = cv2.undistortPoints(px.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    rays = np.c_[n, np.ones(len(n))] @ R          # camera -> world directions
    lam = -Cw[2] / rays[:, 2]
    return Cw[None, :2] + lam[:, None] * rays[:, :2], lam


def floor_terms(x, pts, along):
    K, dist, R, tv, Cw = model(x)
    w0, l0 = backproject(pts, K, dist, R, Cw)
    w1, _ = backproject(pts + 2.0 * along, K, dist, R, Cw)
    d = w1 - w0
    dn = np.linalg.norm(d, axis=1) + 1e-12
    cosax = np.maximum(np.abs(d[:, 0]), np.abs(d[:, 1])) / dn
    ang = np.arccos(np.clip(cosax, 0, 1))          # deviation from nearest tile axis
    along_y = np.abs(d[:, 1]) > np.abs(d[:, 0])
    coord = np.where(along_y, w0[:, 0], w0[:, 1])
    mod = (coord - np.round(coord)) * (2.0 / dn)
    bad = ~np.isfinite(mod) | (l0 <= 0)
    mod[bad] = 10.0; ang[bad | ~np.isfinite(ang)] = 0.5
    return ang, mod, w0


def vert_terms(x, vsegs):
    K, dist, R, tv, Cw = model(x)
    p1 = cv2.undistortPoints(vsegs[:, :2].reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
    p2 = cv2.undistortPoints(vsegs[:, 2:].reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
    m, d = (p1 + p2) / 2, p2 - p1
    L = np.linalg.norm(d, axis=1) + 1e-9
    d /= L[:, None]
    v = K @ R[:, 2]
    u = v[:2][None, :] - m * v[2]
    u /= np.linalg.norm(u, axis=1)[:, None] + 1e-12
    return np.abs(d[:, 0] * u[:, 1] - d[:, 1] * u[:, 0]), L


def node_terms(x, seed):
    """Adjacent hand-read crossings must be exactly one tile apart and at right angles."""
    K, dist, R, tv, Cw = model(x)
    keys = list(seed)
    w, lam = backproject(np.array([seed[k] for k in keys], float), K, dist, R, Cw)
    pos = dict(zip(keys, w))
    res = []
    for (i, j) in keys:
        a = pos[(i, j)]
        r_ = pos.get((i + 1, j)); c_ = pos.get((i, j + 1))
        if r_ is not None:
            res.append(np.linalg.norm(r_ - a) - 1.0)
        if c_ is not None:
            res.append(np.linalg.norm(c_ - a) - 1.0)
        if r_ is not None and c_ is not None:
            u, v = r_ - a, c_ - a
            res.append(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
    res = np.array(res)
    res[~np.isfinite(res)] = 5.0
    return res


def load(cam):
    img = cv2.imread('data/%s_bg.jpg' % cam)
    fm = mask(cam)
    pts, along, _ = ridges(img, cv2.erode(fm, np.ones((9, 9), np.uint8)))
    segs = segments(img, min_len=30)
    mid = ((segs[:, :2] + segs[:, 2:]) / 2).astype(int)
    inside = fm[np.clip(mid[:, 1], 0, H - 1), np.clip(mid[:, 0], 0, W - 1)] > 0
    L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    ang = np.degrees(np.arctan2(np.abs(segs[:, 3] - segs[:, 1]), np.abs(segs[:, 2] - segs[:, 0])))
    vsegs = segs[(~inside) & (L >= 90) & (ang > 50)]
    return img, pts, along, vsegs


def stage1(pts, along, vsegs):
    sub = np.random.RandomState(0).choice(len(pts), min(1200, len(pts)), replace=False)
    P, A = pts[sub], along[sub]
    t_f, t_v = np.radians(3.0), np.sin(np.radians(1.2))
    best = []
    for f in np.linspace(0.4, 1.2, 9) * W:
        for k1 in (0.0, -0.12, -0.25):
            for pitch in np.radians(np.arange(12, 75, 4)):
                for roll in np.radians(np.arange(-8, 9, 2)):
                    xv = np.array([f, k1, 0, 0, pitch, roll, 0, 0, 5.0])
                    sv, _ = vert_terms(xv, vsegs)
                    vscore = np.mean(sv < t_v)
                    for yaw in np.radians(np.arange(0, 90, 5)):
                        x = xv.copy(); x[3] = yaw
                        ang, _, _ = floor_terms(x, P, A)
                        fscore = np.mean(ang < t_f)
                        best.append((fscore + 0.7 * vscore, fscore, vscore, x))
    best.sort(key=lambda b: -b[0])
    return best


def fit(cam):
    img, pts, along, vsegs = load(cam)
    seed = MANUAL_SEED[cam]
    cands = stage1(pts, along, vsegs)
    print('%s: %d ridge pts, %d vertical segs' % (cam, len(pts), len(vsegs)))
    for c in cands[:5]:
        x = c[3]
        print('  s1 %.3f (floor %.2f vert %.2f) f=%.0f k1=%.2f yaw=%.0f pitch=%.0f roll=%.0f'
              % (c[0], c[1], c[2], x[0], x[1], np.degrees(x[3]), np.degrees(x[4]), np.degrees(x[5])))
    finals = []
    seen = []
    for c in cands[:60]:
        x = c[3].copy()
        key = (round(x[0] / 300), round(np.degrees(x[3]) / 10), round(np.degrees(x[4]) / 6), round(np.degrees(x[5]) / 4))
        if key in seen:
            continue
        seen.append(key)
        if len(seen) > 6:
            break
        # stage 1b: refine directions continuously
        fun_dir = lambda z: np.concatenate([floor_terms(z, pts, along)[0] * 300, vert_terms(z, vsegs)[0] * 300,
                                            node_terms(z, seed) * 150])
        lo = [0.3 * W, -0.7, -1e-9, -np.pi, np.radians(15), np.radians(-8), -1e3, -1e3, 0.5]
        hi = [2.0 * W, 0.4, 1e-9, np.pi, np.radians(75), np.radians(8), 1e3, 1e3, 60]
        x = np.clip(x, lo, hi)
        x = least_squares(fun_dir, x, loss='soft_l1', f_scale=3.0, bounds=(lo, hi), x_scale='jac', max_nfev=200).x
        # stage 2: height and grid phase from the modulo residual
        best2 = None
        for h in [x[8]]:
            for ox in np.linspace(0, 1, 10, endpoint=False):
                for oy in np.linspace(0, 1, 10, endpoint=False):
                    z = x.copy(); z[6], z[7], z[8] = ox, oy, h
                    ang, mod, _ = floor_terms(z, pts[::4], along[::4])
                    ok = ang < np.radians(4)
                    if ok.sum() < 50:
                        continue
                    s = np.mean(np.abs(mod[ok]) < 1.5)
                    if best2 is None or s > best2[0]:
                        best2 = (s, z)
        if best2 is None:
            continue
        x = best2[1]
        # stage 3: joint robust solve
        for free_k2 in (False, True):
            ang, mod, _ = floor_terms(x, pts, along)
            sel = (ang < np.radians(8)) & (np.abs(mod) < 5)
            P, A = pts[sel], along[sel]
            sv, L = vert_terms(x, vsegs)
            V = vsegs[sv < np.sin(np.radians(4))]
            lo[2], hi[2] = (-0.6, 0.6) if free_k2 else (-1e-9, 1e-9)
            x[2] = np.clip(x[2], lo[2], hi[2])
            fun = lambda z: np.concatenate([floor_terms(z, P, A)[1],
                                            vert_terms(z, V)[0] * vert_terms(z, V)[1] / 2 * 0.5,
                                            node_terms(z, seed) * 150])
            x = least_squares(fun, x, loss='soft_l1', f_scale=1.5, bounds=(lo, hi), x_scale='jac', max_nfev=400).x
        ang, mod, _ = floor_terms(x, P, A)
        sv, L = vert_terms(x, V)
        vpx = sv * L / 2
        finals.append((np.median(np.abs(mod)), x, len(P), np.percentile(np.abs(mod), 90), len(V), np.median(vpx), best2[0]))
        nt = node_terms(x, seed)
        print('     seed tile-size/angle errors: median %.3f max %.3f' % (np.median(np.abs(nt)), np.abs(nt).max()))
        print('  -> floor %d pts med %.2f p90 %.2f px | vertical %d med %.2f px | f=%.0f k1=%.3f k2=%.3f yaw=%.1f '
              'pitch=%.1f roll=%.2f h=%.2f tiles (phase score %.2f)'
              % (len(P), finals[-1][0], finals[-1][3], len(V), finals[-1][5], x[0], x[1], x[2], np.degrees(x[3]),
                 np.degrees(x[4]), np.degrees(x[5]), x[8], best2[0]))
    finals.sort(key=lambda r: r[0] - 0.002 * r[2])
    return img, finals[0][1]


def draw(cam, img, x):
    K, dist, R, tv, Cw = model(x)
    rv, _ = cv2.Rodrigues(R)
    vis = (img * 0.55).astype(np.uint8)
    for n in range(int(Cw[0]) - 25, int(Cw[0]) + 26):
        for axis in (0, 1):
            t = np.linspace(-25, 25, 1000)
            wp = np.float32([(n, Cw[1] + tt, 0) if axis == 0 else (Cw[0] + tt, n, 0) for tt in t])
            zc = (wp @ R.T + tv.reshape(1, 3))[:, 2]
            wp = wp[zc > 0.5]
            if len(wp) < 2:
                continue
            pp = cv2.projectPoints(wp, rv, tv, K, dist)[0].reshape(-1, 2)
            ok = (pp[:, 0] > -100) & (pp[:, 0] < W + 100) & (pp[:, 1] > -100) & (pp[:, 1] < H + 100)
            idx = np.nonzero(ok)[0]
            if len(idx) < 2:
                continue
            for run in np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1):
                if len(run) > 1:
                    cv2.polylines(vis, [pp[run].astype(np.int32)], False, (0, 220, 255) if axis == 0 else (255, 90, 255), 2)
    cv2.imwrite('data/%s_selfcal.jpg' % cam, vis)
    cv2.imwrite('data/%s_selfcal_small.jpg' % cam, cv2.resize(vis, (1280, 720)))


if __name__ == '__main__':
    import sys, time
    out = {}
    for cam in sys.argv[1:] or ('cam2', 'cam1'):
        t = time.time()
        img, x = fit(cam)
        draw(cam, img, x)
        out[cam] = dict(zip(('f', 'k1', 'k2', 'yaw', 'pitch', 'roll', 'cx', 'cy', 'h'), map(float, x)))
        print('  %.0fs' % (time.time() - t))
    json.dump(out, open('data/selfcal.json', 'w'), indent=1)
