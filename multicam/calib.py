"""Grow the tile lattice, fit a global camera model, prune, re-grow with the model."""
import cv2, json, numpy as np
from seams import seam_response
from rooms import mask
from lattice import snap
from grow import grow

W, H = 2560, 1440
FLAGS = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO |
         cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3)


def solve(nodes, K=None, dist=None):
    keys = sorted(nodes)
    obj = np.float32([(i, j, 0) for i, j in keys])
    img = np.float32([nodes[k] for k in keys])
    if K is None:
        K = np.array([[0.6 * W, 0, W / 2], [0, 0.6 * W, H / 2], [0, 0, 1]])
        dist = np.zeros(5)
    rms, K, dist, rv, tv = cv2.calibrateCamera([obj], [img], (W, H), K.copy(), dist.copy(), flags=FLAGS)
    pr, _ = cv2.projectPoints(obj, rv[0], tv[0], K, dist)
    err = np.linalg.norm(pr.reshape(-1, 2) - img, axis=1)
    return K, dist, rv[0], tv[0], rms, dict(zip(keys, err))


def run(cam):
    img_bgr, nodes = grow(cam)
    resp = seam_response(img_bgr).astype(np.float32)
    fmask = cv2.erode(mask(cam), np.ones((7, 7), np.uint8))
    K = dist = None
    for it in range(8):
        K, dist, rv, tv, rms, err = solve(nodes, K, dist)
        med = np.median(list(err.values()))
        bad = [k for k, e in err.items() if e > max(4.0, 4 * med)]
        for k in bad:
            nodes.pop(k)
        K, dist, rv, tv, rms, err = solve(nodes, K, dist)
        # re-grow with the global model: predict a wide index window
        keys = np.array(list(nodes.keys()))
        i0, j0 = keys.min(0) - 6
        i1, j1 = keys.max(0) + 6
        world = np.float32([(i, j, 0) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)])
        R, _ = cv2.Rodrigues(rv)
        zc = (world @ R.T + tv.reshape(1, 3))[:, 2]
        world = world[zc > 0.5]
        P = cv2.projectPoints(world, rv, tv, K, dist)[0].reshape(-1, 2)
        Pa = cv2.projectPoints(world + np.float32([0.3, 0, 0]), rv, tv, K, dist)[0].reshape(-1, 2)
        Pb = cv2.projectPoints(world + np.float32([0, 0.3, 0]), rv, tv, K, dist)[0].reshape(-1, 2)
        size = np.minimum(np.linalg.norm(Pa - P, axis=1), np.linalg.norm(Pb - P, axis=1)) / 0.3
        snapped = snap(resp, fmask, P, Pb - P, Pa - P, size, radius_frac=0.08, min_ncc=0.33)
        added = 0
        for w, s, p_, sz in zip(world, snapped, P, size):
            k = (int(w[0]), int(w[1]))
            if s is None or np.hypot(s[0] - p_[0], s[1] - p_[1]) > max(3.0, 0.06 * sz):
                continue
            if k in nodes:
                nodes[k] = (float(s[0]), float(s[1]))
        print('  it %d: nodes %d (+%d, -%d), rms %.2f px, f=%.0f, k1=%.4f k2=%.4f'
              % (it, len(nodes), added, len(bad), rms, K[0, 0], dist.ravel()[0], dist.ravel()[1]))
        if added == 0 and not bad:
            break
    K, dist, rv, tv, rms, err = solve(nodes, K, dist)
    R, _ = cv2.Rodrigues(rv)
    centre = -R.T @ tv.ravel()
    print('  FINAL %s: %d nodes, rms %.2f px (median %.2f, p95 %.2f), f=%.0f px (hfov %.1f deg), k1=%.4f k2=%.4f, '
          'height %.3f tiles' % (cam, len(nodes), rms, np.median(list(err.values())), np.percentile(list(err.values()), 95),
                                 K[0, 0], np.degrees(2 * np.arctan(W / 2 / K[0, 0])), dist.ravel()[0], dist.ravel()[1], abs(centre[2])))
    vis = (img_bgr * 0.5).astype(np.uint8)
    keys = np.array(list(nodes.keys()))
    i0, j0 = keys.min(0) - 12; i1, j1 = keys.max(0) + 12
    for i in range(i0, i1 + 1):
        line = np.float32([(i, j, 0) for j in np.linspace(j0, j1, 200)])
        zc = (line @ R.T + tv.reshape(1, 3))[:, 2]
        pts = cv2.projectPoints(line[zc > 0.3], rv, tv, K, dist)[0].reshape(-1, 2)
        cv2.polylines(vis, [pts.astype(np.int32)], False, (255, 80, 255), 1)
    for j in range(j0, j1 + 1):
        line = np.float32([(i, j, 0) for i in np.linspace(i0, i1, 200)])
        zc = (line @ R.T + tv.reshape(1, 3))[:, 2]
        pts = cv2.projectPoints(line[zc > 0.3], rv, tv, K, dist)[0].reshape(-1, 2)
        cv2.polylines(vis, [pts.astype(np.int32)], False, (0, 200, 255), 1)
    for k, (x, y) in nodes.items():
        cv2.circle(vis, (int(x), int(y)), 7, (0, 255, 0) if err[k] < 2 else (0, 0, 255), 2)
    cv2.imwrite('data/%s_calib.jpg' % cam, vis)
    cv2.imwrite('data/%s_calib_small.jpg' % cam, cv2.resize(vis, (1280, 720)))
    return dict(K=K.tolist(), dist=dist.ravel().tolist(), rvec=rv.ravel().tolist(), tvec=tv.ravel().tolist(),
                rms=float(rms), nodes={'%d,%d' % k: v for k, v in nodes.items()})


if __name__ == '__main__':
    import sys
    out = {}
    for cam in sys.argv[1:] or ('cam1', 'cam2'):
        out[cam] = run(cam)
    json.dump(out, open('data/calib_tiles.json', 'w'), indent=1)
