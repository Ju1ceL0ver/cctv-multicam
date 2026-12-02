import cv2, json, numpy as np
from scipy.optimize import least_squares
from lines import segments
from rooms import mask
from manhattan import undistort, vps, W, H

TAU = np.sin(np.radians(1.0))


def split(segs, m):
    mid = ((segs[:, :2] + segs[:, 2:]) / 2).astype(int)
    inside = m[np.clip(mid[:, 1], 0, H - 1), np.clip(mid[:, 0], 0, W - 1)] > 0
    L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    ang = np.degrees(np.arctan2(np.abs(segs[:, 3] - segs[:, 1]), np.abs(segs[:, 2] - segs[:, 0])))
    floor = segs[inside & (L >= 30)]
    vert = segs[(~inside) & (L >= 110) & (ang > 60)]
    return floor, vert


def ang_res(segs, params, fams):
    lam = params[1]
    p1, p2 = undistort(segs[:, :2], lam), undistort(segs[:, 2:], lam)
    m, d = (p1 + p2) / 2, p2 - p1
    L = np.linalg.norm(d, axis=1)
    d = d / L[:, None]
    V = vps(params)
    R = []
    for k in fams:
        v = V[k]
        u = v[:2][None, :] - m * v[2]
        u = u / (np.linalg.norm(u, axis=1)[:, None] + 1e-12)
        R.append(np.abs(d[:, 0] * u[:, 1] - d[:, 1] * u[:, 0]))
    R = np.stack(R, 1)
    return R.min(1), R.argmin(1), np.sqrt(L / 100.0)


def residuals(params, floor, vert):
    rf, _, wf = ang_res(floor, params, (0, 1))
    rv, _, wv = ang_res(vert, params, (2,))
    return np.concatenate([2.0 * wf * TAU * np.tanh(rf / TAU), wv * TAU * np.tanh(rv / TAU)])


def fit(floor, vert):
    starts = []
    for f in (0.5 * W, 0.7 * W, 0.95 * W):
        for lam in (0.0, -0.2):
            for yaw in np.radians(np.arange(0, 90, 6)):
                for pitch in np.radians(np.arange(10, 85, 5)):
                    for roll in np.radians((-4, 0, 4)):
                        p = (f, lam, yaw, pitch, roll)
                        starts.append((float((residuals(p, floor, vert) ** 2).sum()), p))
    starts.sort(key=lambda x: x[0])
    sols = []
    for _, p0 in starts[:15]:
        r = least_squares(residuals, p0, args=(floor, vert), x_scale=(300, 0.05, 0.05, 0.05, 0.02),
                          bounds=([0.3 * W, -0.6, -np.pi, 0.05, -0.5], [2.5 * W, 0.3, np.pi, 1.55, 0.5]))
        sols.append((float((r.fun ** 2).sum()), r.x))
    sols.sort(key=lambda x: x[0])
    return sols


if __name__ == '__main__':
    out = {}
    for cam in ('cam1', 'cam2'):
        img = cv2.imread('data/%s_bg.jpg' % cam)
        segs = segments(img, min_len=30)
        floor, vert = split(segs, mask(cam))
        sols = fit(floor, vert)
        print(cam, 'floor segs', len(floor), 'vertical segs', len(vert))
        for s, p in sols[:4]:
            print('  cost %.4f f=%.0f lam=%.3f yaw=%.2f pitch=%.2f roll=%.2f'
                  % (s, p[0], p[1], np.degrees(p[2]) % 90, np.degrees(p[3]), np.degrees(p[4])))
        p = sols[0][1]
        rf, ff, _ = ang_res(floor, p, (0, 1)); rv, _, _ = ang_res(vert, p, (2,))
        print('  inliers: floor %d/%d (X %d, Y %d), vertical %d/%d'
              % ((rf < TAU).sum(), len(floor), ((rf < TAU) & (ff == 0)).sum(), ((rf < TAU) & (ff == 1)).sum(),
                 (rv < TAU).sum(), len(vert)))
        vis = (img * 0.45).astype(np.uint8)
        for poly in __import__('rooms').polygons(cam):
            cv2.polylines(vis, [poly.astype(np.int32)], True, (255, 255, 255), 2)
        for (x1, y1, x2, y2), r_, k in zip(floor, rf, ff):
            cv2.line(vis, (int(x1), int(y1)), (int(x2), int(y2)), [(0, 200, 255), (255, 80, 255)][k] if r_ < TAU else (80, 80, 80), 4)
        for (x1, y1, x2, y2), r_ in zip(vert, rv):
            cv2.line(vis, (int(x1), int(y1)), (int(x2), int(y2)), (80, 255, 80) if r_ < TAU else (80, 80, 80), 4)
        cv2.imwrite('data/%s_m2.jpg' % cam, cv2.resize(vis, (1280, 720)))
        out[cam] = dict(zip(('f', 'lam', 'yaw', 'pitch', 'roll'), map(float, p)))
    json.dump(out, open('data/manhattan2.json', 'w'), indent=1)
