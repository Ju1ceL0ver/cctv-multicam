"""Camera model from whole seams, not just crossings.

Along every seam between two lattice nodes the seam centre is located with
sub-pixel precision at many points (search across the seam on the smoothed
black-hat response). Each such point lies on a known world line: row X = i or
column Y = j on the floor (tile units). The model (f, k1, k2, R, t) is solved so
every seam point, back-projected onto the floor, lands on its line; residuals
are converted back to pixels with the local image scale. Thousands of points
across the image pin down distortion far better than a few dozen crossings."""
import cv2, json, numpy as np
from scipy.optimize import least_squares
from seams import seam_response

W, H = 2560, 1440


def sample_seams(resp, nodes, step=4, search=7):
    g = cv2.GaussianBlur(resp, (0, 0), 1.5)
    pts, lab = [], []                 # lab: (axis, value) axis 0 -> X=i line, 1 -> Y=j line
    for (i, j), p in nodes.items():
        for axis, nb in ((0, (i, j + 1)), (1, (i + 1, j))):
            q = nodes.get(nb)
            if q is None:
                continue
            a, b = np.array(p), np.array(q)
            L = np.linalg.norm(b - a)
            if L < 20:
                continue
            d = (b - a) / L
            n = np.array([-d[1], d[0]])
            for t in np.arange(0.12 * L, 0.88 * L, step):
                c = a + d * t
                offs = np.arange(-search, search + 1)
                xs = c[0] + n[0] * offs; ys = c[1] + n[1] * offs
                if xs.min() < 1 or ys.min() < 1 or xs.max() > W - 2 or ys.max() > H - 2:
                    continue
                v = cv2.remap(g, xs.astype(np.float32).reshape(1, -1), ys.astype(np.float32).reshape(1, -1),
                              cv2.INTER_LINEAR)[0]
                k = int(np.argmax(v))
                if k == 0 or k == len(v) - 1 or v[k] < 3.0:
                    continue
                den = v[k - 1] - 2 * v[k] + v[k + 1]
                sub = 0.0 if abs(den) < 1e-6 else 0.5 * (v[k - 1] - v[k + 1]) / den
                o = offs[k] + sub
                pts.append(c + n * o)
                lab.append((axis, i if axis == 0 else j))
    return np.array(pts, np.float64), np.array(lab, np.float64)


def unpack(x):
    f, k1, k2 = x[:3]
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    dist = np.array([k1, k2, 0, 0, 0])
    return K, dist, x[3:6], x[6:9]


def floor_hits(px, K, dist, rv, tv):
    nrm = cv2.undistortPoints(px.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    R, _ = cv2.Rodrigues(rv)
    C = -R.T @ tv
    rays = np.c_[nrm, np.ones(len(nrm))] @ R          # R^T * ray, row-wise
    lam = -C[2] / rays[:, 2]
    return C[None, :2] + lam[:, None] * rays[:, :2], lam


def residuals(x, pts, lab, nodes_img, nodes_obj, scale):
    K, dist, rv, tv = unpack(x)
    w, lam = floor_hits(pts, K, dist, rv, tv)
    r_line = (w[np.arange(len(w)), lab[:, 0].astype(int)] - lab[:, 1]) * scale
    r_line[~np.isfinite(r_line) | (lam < 0)] = 50.0
    proj = cv2.projectPoints(nodes_obj, rv, tv, K, dist)[0].reshape(-1, 2)
    r_node = (proj - nodes_img).ravel()
    return np.concatenate([r_line, 0.5 * r_node])


def refine(cam, init, nodes):
    img = cv2.imread('data/%s_bg.jpg' % cam)
    resp = seam_response(img).astype(np.float32)
    pts, lab = sample_seams(resp, nodes)
    keys = sorted(nodes)
    nodes_obj = np.float32([(i, j, 0) for i, j in keys])
    nodes_img = np.float32([nodes[k] for k in keys])
    # Start from a sane lens (the node-only fit over-bent distortion) and a PnP pose.
    best = None
    for f0 in (0.45 * W, 0.55 * W, 0.7 * W):
        for k10 in (-0.05, -0.15, -0.25):
            K0 = np.array([[f0, 0, W / 2], [0, f0, H / 2], [0, 0, 1]]); d0 = np.array([k10, 0, 0, 0, 0])
            ok, rv0, tv0 = cv2.solvePnP(nodes_obj, nodes_img, K0, d0, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                continue
            e = np.linalg.norm(cv2.projectPoints(nodes_obj, rv0, tv0, K0, d0)[0].reshape(-1, 2) - nodes_img, axis=1)
            if best is None or np.median(e) < best[0]:
                best = (np.median(e), np.r_[f0, k10, 0.0, rv0.ravel(), tv0.ravel()])
    x = best[1]
    print('  %s init: node median %.2f px, f=%.0f k1=%.2f' % (cam, best[0], x[0], x[1]))
    # pixels per tile at each seam point, for turning floor residuals into pixels
    def local_scale(x):
        K, dist, rv, tv = unpack(x)
        w, _ = floor_hits(pts, K, dist, rv, tv)
        wp = np.c_[w, np.zeros(len(w))].astype(np.float32)
        p0 = cv2.projectPoints(wp, rv, tv, K, dist)[0].reshape(-1, 2)
        p1 = cv2.projectPoints(wp + np.float32([0.05, 0.05, 0]), rv, tv, K, dist)[0].reshape(-1, 2)
        s = np.linalg.norm(p1 - p0, axis=1) / (0.05 * np.sqrt(2))
        return np.where(np.isfinite(s), s, 50.0)
    for stage, fix_k2 in ((0, True), (1, True), (2, False), (3, False)):
        scale = local_scale(x)
        lo = [0.3 * W, -1.0, -1.0 if not fix_k2 else -1e-9] + [-np.inf] * 6
        hi = [2.0 * W, 1.0, 1.0 if not fix_k2 else 1e-9] + [np.inf] * 6
        x[2] = np.clip(x[2], lo[2], hi[2])
        r = least_squares(residuals, x, args=(pts, lab, nodes_img, nodes_obj, scale), loss='huber',
                          f_scale=1.5, bounds=(lo, hi), x_scale='jac', max_nfev=400)
        x = r.x
        res = residuals(x, pts, lab, nodes_img, nodes_obj, scale)
        rl = np.abs(res[:len(pts)])
        # drop seam samples that sit on scratches rather than the seam
        keep = rl < max(3.0, 3.5 * np.median(rl))
        pts, lab, scale = pts[keep], lab[keep], scale[keep]
        K, dist, rv, tv = unpack(x)
        rn = np.linalg.norm(cv2.projectPoints(nodes_obj, rv, tv, K, dist)[0].reshape(-1, 2) - nodes_img, axis=1)
        print('  %s stage %d: seam pts %d, seam residual median %.2f px p90 %.2f | node median %.2f p90 %.2f | '
              'f=%.0f k1=%.4f k2=%.4f' % (cam, stage, len(pts), np.median(rl[keep]), np.percentile(rl[keep], 90),
                                          np.median(rn), np.percentile(rn, 90), x[0], x[1], x[2]))
    K, dist, rv, tv = unpack(x)
    R, _ = cv2.Rodrigues(rv)
    C = -R.T @ tv
    print('  %s: hfov %.1f deg, camera height %.3f tiles' % (cam, np.degrees(2 * np.arctan(W / 2 / x[0])), C[2]))
    return dict(K=K.tolist(), dist=dist.tolist(), rvec=list(rv), tvec=list(tv), seam_points=int(len(pts)),
                seam_median_px=float(np.median(rl[keep])), height_tiles=float(C[2]))


if __name__ == '__main__':
    import sys
    d = json.load(open('data/calib_tiles.json'))
    out = {}
    for cam in sys.argv[1:] or ('cam2', 'cam1'):
        nodes = {tuple(map(int, k.split(','))): tuple(v) for k, v in d[cam]['nodes'].items()}
        out[cam] = refine(cam, d[cam], nodes)
    json.dump(out, open('data/calib_refined.json', 'w'), indent=1)
