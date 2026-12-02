"""Floor seams (modulo the tile grid) + vertical structures, jointly.

Seams alone admit a mirrored/tilted-horizon solution that fits the floor just as
well. Vertical edges (posts, walls, hanging panels) must converge on the
vertical vanishing point, which fixes pitch and roll and removes it; the camera
is also required to be above the floor."""
import cv2, json, numpy as np
from scipy.optimize import least_squares
from rooms import mask
from grow import MANUAL_SEED
from lines import segments
from wrapfit import ridges, to_floor, W, H

TAU_V = np.sin(np.radians(1.0))


def unpack(x):
    K = np.array([[x[0], 0, W / 2], [0, x[0], H / 2], [0, 0, 1]])
    return K, np.array([x[1], x[2], 0, 0, 0]), x[3:6], x[6:9]


def floor_res(x, pts, along):
    K, dist, rv, tv = unpack(x)
    w0, l0 = to_floor(pts, K, dist, rv, tv)
    w1, _ = to_floor(pts + 2.0 * along, K, dist, rv, tv)
    d = w1 - w0
    dn = np.linalg.norm(d, axis=1) + 1e-9
    ppt = 2.0 / dn
    along_y = np.abs(d[:, 1]) > np.abs(d[:, 0])
    coord = np.where(along_y, w0[:, 0], w0[:, 1])
    r = (coord - np.round(coord)) * ppt
    r[~np.isfinite(r) | (l0 < 0)] = 10.0
    cosax = np.maximum(np.abs(d[:, 0]), np.abs(d[:, 1])) / dn
    return r, w0, cosax


def vert_res(x, vsegs):
    K, dist, rv, tv = unpack(x)
    R, _ = cv2.Rodrigues(rv)
    p1 = cv2.undistortPoints(vsegs[:, :2].reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
    p2 = cv2.undistortPoints(vsegs[:, 2:].reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
    m, d = (p1 + p2) / 2, p2 - p1
    L = np.linalg.norm(d, axis=1) + 1e-9
    d /= L[:, None]
    v = K @ R[:, 2]
    u = v[:2][None, :] - m * v[2]
    u /= np.linalg.norm(u, axis=1)[:, None] + 1e-12
    s = d[:, 0] * u[:, 1] - d[:, 1] * u[:, 0]
    return s * L / 2                                   # pixel offset of the segment end


def height(x):
    K, dist, rv, tv = unpack(x)
    R, _ = cv2.Rodrigues(rv)
    C = -R.T @ tv
    # "up" is the side of the floor the vertical structures stand on, i.e. the camera side
    return C


def fit(cam):
    img = cv2.imread('data/%s_bg.jpg' % cam)
    fm = mask(cam)
    pts, along, _ = ridges(img, cv2.erode(fm, np.ones((9, 9), np.uint8)))
    segs = segments(img, min_len=30)
    mid = ((segs[:, :2] + segs[:, 2:]) / 2).astype(int)
    inside = fm[np.clip(mid[:, 1], 0, H - 1), np.clip(mid[:, 0], 0, W - 1)] > 0
    L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    ang = np.degrees(np.arctan2(np.abs(segs[:, 3] - segs[:, 1]), np.abs(segs[:, 2] - segs[:, 0])))
    vsegs = segs[(~inside) & (L >= 90) & (ang > 55)]
    seed = MANUAL_SEED[cam]
    obj = np.float32([(c, r, 0) for (r, c) in seed]); ipt = np.float32([seed[k] for k in seed])
    cands = []
    for f0 in np.linspace(0.3, 1.1, 17) * W:
        for k10 in (0.0, -0.1, -0.2, -0.3):
            K0 = np.array([[f0, 0, W / 2], [0, f0, H / 2], [0, 0, 1]]); d0 = np.array([k10, 0, 0, 0, 0])
            for flag in (cv2.SOLVEPNP_ITERATIVE, cv2.SOLVEPNP_IPPE):
                ok, rv, tv = cv2.solvePnP(obj, ipt, K0, d0, flags=flag)
                if not ok:
                    continue
                x = np.r_[f0, k10, 0.0, rv.ravel(), tv.ravel()]
                rvv = vert_res(x, vsegs)
                vs = np.mean(np.abs(rvv) < 4.0)
                e = np.linalg.norm(cv2.projectPoints(obj, rv, tv, K0, d0)[0].reshape(-1, 2) - ipt, axis=1).mean()
                cands.append((vs - 0.01 * e, x, vs, e))
    cands.sort(key=lambda c: -c[0])
    print('%s: %d ridge pts, %d vertical segs; best starts:' % (cam, len(pts), len(vsegs)),
          ['f=%.0f k1=%.1f vert=%.2f seed=%.1fpx' % (c[1][0], c[1][1], c[2], c[3]) for c in cands[:3]])
    results = []
    for _, x0, _, _ in cands[:4]:
        x = x0.copy()
        centre = obj[:, :2].mean(0)
        for radius, free_k2 in ((3, False), (6, False), (10, False), (40, False), (40, True)):
            rf, w0, cosax = floor_res(x, pts, along)
            sel = (np.linalg.norm(w0 - centre, axis=1) < radius) & (cosax > np.cos(np.radians(12))) & (np.abs(rf) < 6)
            P, A = pts[sel], along[sel]
            vsel = np.abs(vert_res(x, vsegs)) < 25
            V = vsegs[vsel]
            lo = [0.3 * W, -0.8, -0.8 if free_k2 else -1e-9] + [-np.inf] * 6
            hi = [2.0 * W, 0.4, 0.8 if free_k2 else 1e-9] + [np.inf] * 6
            x[2] = np.clip(x[2], lo[2], hi[2])
            fun = lambda z: np.concatenate([floor_res(z, P, A)[0], 0.5 * vert_res(z, V)])
            x = least_squares(fun, x, loss='soft_l1', f_scale=1.5, bounds=(lo, hi), x_scale='jac', max_nfev=300).x
        rf, w0, cosax = floor_res(x, P, A)
        rv_ = vert_res(x, V)
        C = height(x)
        results.append((np.median(np.abs(rf)) + 0.3 * np.median(np.abs(rv_)), x, len(P), np.median(np.abs(rf)),
                        np.percentile(np.abs(rf), 90), len(V), np.median(np.abs(rv_)), C))
    results.sort(key=lambda r: r[0])
    for r in results:
        print('  f=%.0f k1=%.3f k2=%.3f | floor %d pts med %.2f p90 %.2f px | vertical %d med %.2f px | camera %s tiles'
              % (r[1][0], r[1][1], r[1][2], r[2], r[3], r[4], r[5], r[6], np.round(r[7], 2)))
    return results[0][1]


def draw(cam, x):
    img = cv2.imread('data/%s_bg.jpg' % cam)
    K, dist, rv, tv = unpack(x)
    R, _ = cv2.Rodrigues(rv)
    C = -R.T @ tv
    vis = (img * 0.55).astype(np.uint8)
    for n in range(int(C[0]) - 25, int(C[0]) + 26):
        for axis in (0, 1):
            t = np.linspace(-25, 25, 800)
            wp = np.float32([(n, C[1] + tt, 0) if axis == 0 else (C[0] + tt, n, 0) for tt in t])
            zc = (wp @ R.T + tv.reshape(1, 3))[:, 2]
            wp = wp[zc > 0.5]
            if len(wp) < 2:
                continue
            pp = cv2.projectPoints(wp, rv, tv, K, dist)[0].reshape(-1, 2)
            ok = (pp[:, 0] > -200) & (pp[:, 0] < W + 200) & (pp[:, 1] > -200) & (pp[:, 1] < H + 200)
            # split into runs so off-screen jumps do not draw long chords
            idx = np.nonzero(ok)[0]
            if len(idx) < 2:
                continue
            runs = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
            for run in runs:
                if len(run) > 1:
                    cv2.polylines(vis, [pp[run].astype(np.int32)], False,
                                  (0, 220, 255) if axis == 0 else (255, 90, 255), 2)
    cv2.imwrite('data/%s_wrap2.jpg' % cam, vis)
    cv2.imwrite('data/%s_wrap2_small.jpg' % cam, cv2.resize(vis, (1280, 720)))


if __name__ == '__main__':
    import sys
    out = {}
    for cam in sys.argv[1:] or ('cam2', 'cam1'):
        x = fit(cam)
        draw(cam, x)
        out[cam] = list(map(float, x))
    json.dump(out, open('data/wrapfit2.json', 'w'), indent=1)
