"""Self-calibration of a fixed camera from the room itself: focal length, lens
distortion and orientation, with no markers and no site visit.

The shop is a 'Manhattan' scene: tile seams run along two perpendicular floor
axes, and posts, walls and display panels are vertical. Line segments are
detected on the image; the camera parameters are the ones under which every
segment points at one of three mutually orthogonal vanishing points. Segments
that fit none (angled display stands, scratches) fall out through a robust loss.
"""
import cv2, numpy as np
from scipy.optimize import least_squares
from lines import segments

W, H = 2560, 1440
C = np.array([W / 2.0, H / 2.0])
S = W / 2.0                                   # radius normaliser for distortion


def undistort(p, lam):
    """Division model: p_u = c + (p_d - c) / (1 + lam * r^2), r normalised by S."""
    d = (p - C) / S
    r2 = (d ** 2).sum(-1, keepdims=True)
    return C + S * d / (1.0 + lam * r2)


def rot(yaw, pitch, roll):
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rz_w = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    B = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)      # world Y forward, Z up
    cp, sp = np.cos(pitch), np.sin(pitch)
    Rx_c = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])       # tilt down
    cr, sr = np.cos(roll), np.sin(roll)
    Rz_c = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Rz_c @ Rx_c @ B @ Rz_w


def vps(params):
    f, lam, yaw, pitch, roll = params
    K = np.array([[f, 0, C[0]], [0, f, C[1]], [0, 0, 1]])
    return (K @ rot(yaw, pitch, roll)).T                          # rows: VP of world X, Y, Z


def residuals(params, segs, tau=np.sin(np.radians(1.5)), per_family=False):
    f, lam = params[0], params[1]
    p1 = undistort(segs[:, :2], lam)
    p2 = undistort(segs[:, 2:], lam)
    m = (p1 + p2) / 2
    d = p2 - p1
    L = np.linalg.norm(d, axis=1)
    d = d / L[:, None]
    V = vps(params)
    res = []
    for v in V:
        u = v[:2][None, :] - m * v[2]
        u = u / (np.linalg.norm(u, axis=1)[:, None] + 1e-12)
        res.append(np.abs(d[:, 0] * u[:, 1] - d[:, 1] * u[:, 0]))
    R = np.stack(res, 1)
    best = R.min(1)
    fam = R.argmin(1)
    w = np.sqrt(L / 100.0)
    if per_family:
        return best, fam, w
    # truncated quadratic, smoothed so least_squares can move
    return w * tau * np.tanh(best / tau)


def score(params, segs):
    r = residuals(params, segs)
    return float((r ** 2).sum())


def calibrate(segs, verbose=True):
    best = []
    for f in (0.55 * W, 0.75 * W, 1.0 * W):
        for lam in (0.0, -0.15):
            for yaw in np.radians(np.arange(0, 90, 7.5)):
                for pitch in np.radians(np.arange(15, 80, 5)):
                    for roll in np.radians((-6, -3, 0, 3, 6)):
                        p = (f, lam, yaw, pitch, roll)
                        best.append((score(p, segs), p))
    best.sort(key=lambda x: x[0])
    sols = []
    for s0, p0 in best[:12]:
        r = least_squares(residuals, p0, args=(segs,), x_scale=(300, 0.05, 0.05, 0.05, 0.02),
                          bounds=([0.3 * W, -0.6, -np.pi, 0.05, -0.5], [2.5 * W, 0.3, np.pi, 1.55, 0.5]))
        sols.append((score(r.x, segs), r.x))
    sols.sort(key=lambda x: x[0])
    if verbose:
        for s_, p in sols[:5]:
            print('  score %.3f  f=%.0f lam=%.3f yaw=%.1f pitch=%.1f roll=%.2f'
                  % (s_, p[0], p[1], np.degrees(p[2]) % 90, np.degrees(p[3]), np.degrees(p[4])))
    return sols[0][1]


def draw(img, segs, params, path):
    best, fam, _ = residuals(params, segs, per_family=True)
    vis = (img * 0.45).astype(np.uint8)
    cols = [(0, 200, 255), (255, 80, 255), (80, 255, 80)]
    for (x1, y1, x2, y2), b, k in zip(segs, best, fam):
        col = cols[k] if b < np.sin(np.radians(1.5)) else (90, 90, 90)
        cv2.line(vis, (int(x1), int(y1)), (int(x2), int(y2)), col, 3)
    cv2.imwrite(path, cv2.resize(vis, (1280, 720)))
    inl = best < np.sin(np.radians(1.5))
    return [int((inl & (fam == k)).sum()) for k in range(3)]


if __name__ == '__main__':
    import json
    out = {}
    for cam in ('cam1', 'cam2'):
        img = cv2.imread('data/%s_bg.jpg' % cam)
        segs = segments(img, min_len=35)
        print(cam, len(segs), 'segments')
        p = calibrate(segs)
        counts = draw(img, segs, p, 'data/%s_manhattan.jpg' % cam)
        print('  inliers X/Y/Z:', counts)
        out[cam] = {'f': p[0], 'lam': p[1], 'yaw': p[2], 'pitch': p[3], 'roll': p[4]}
    json.dump(out, open('data/manhattan.json', 'w'), indent=1)
