import cv2, json, numpy as np
W, H = 2560, 1440


def project(world, p):
    K, dist = np.array(p['K']), np.array(p['dist'])
    R, _ = cv2.Rodrigues(np.array(p['rvec'])); tv = np.array(p['tvec'])
    c = world @ R.T + tv
    z = c[:, 2]
    xn = c[:, :2] / np.where(z > 1e-6, z, np.nan)[:, None]
    r = np.linalg.norm(xn, axis=1)
    ok = (z > 0.3) & (r < 0.85)                     # inside the field of view: no distortion fold-back
    pp = cv2.projectPoints(world.astype(np.float32), np.array(p['rvec']), tv, K, dist)[0].reshape(-1, 2)
    pp[~ok] = np.nan
    return pp


def draw_lattice(img, p, cam):
    R, _ = cv2.Rodrigues(np.array(p['rvec'])); C = -R.T @ np.array(p['tvec'])
    rho = p['rho']
    vis = img.copy()
    for n in range(int(C[0]) - 40, int(C[0]) + 41):
        for axis in (0, 1):
            t = np.linspace(-60, 60, 3000)
            wp = np.stack([np.full_like(t, n), C[1] + t, 0 * t], 1) if axis == 0 else \
                np.stack([C[0] + t, np.full_like(t, n * rho), 0 * t], 1)
            pp = project(wp, p)
            good = np.isfinite(pp).all(1)
            idx = np.nonzero(good)[0]
            if len(idx) < 2:
                continue
            for run in np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1):
                if len(run) > 1:
                    cv2.polylines(vis, [pp[run].astype(np.int32)], False, (0, 220, 255) if axis == 0 else (255, 90, 255), 1)
    # world verticals 2.5 units tall at a few floor points, to compare with real posts
    for fx in range(int(C[0]) - 20, int(C[0]) + 21, 4):
        for fy in np.arange(C[1] + 10, C[1] + 60, 6):
            seg = np.array([(fx, fy, 0), (fx, fy, 6.0)], float)
            pp = project(seg, p)
            if np.isfinite(pp).all() and (0 <= pp[:, 0]).all() and (pp[:, 0] < W).all() and (0 <= pp[:, 1]).all() and (pp[:, 1] < H).all():
                cv2.line(vis, tuple(pp[0].astype(int)), tuple(pp[1].astype(int)), (60, 255, 60), 2)
    return vis


if __name__ == '__main__':
    d = json.load(open('data/calib_final.json'))
    crops = {'cam1': [(600, 700, 1300, 1100), (1100, 1050, 1900, 1440), (1800, 750, 2560, 1150), (350, 550, 1050, 950)],
             'cam2': [(850, 350, 1400, 700), (700, 900, 1500, 1440), (0, 200, 900, 800), (1400, 600, 2300, 1100)]}
    for cam in ('cam1', 'cam2'):
        img = cv2.imread('data/%s_bg.jpg' % cam)
        vis = draw_lattice(img, d[cam], cam)
        cv2.imwrite('data/%s_verify_small.jpg' % cam, cv2.resize(vis, (1280, 720)))
        tiles = []
        for (x0, y0, x1, y1) in crops[cam]:
            c = cv2.resize(vis[y0:y1, x0:x1], (640, int(640 * (y1 - y0) / (x1 - x0))))
            tiles.append(cv2.copyMakeBorder(c, 0, max(0, 400 - c.shape[0]), 0, 0, cv2.BORDER_CONSTANT)[:400])
        grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        cv2.imwrite('data/%s_verify_crops.jpg' % cam, grid)
