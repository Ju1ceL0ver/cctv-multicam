"""Tile-corner correspondences -> full camera calibration.

1. A rough model (gridfit) renders the floor top-down; the tile lattice's period,
   angle and phase are read off the top view.
2. Predicted lattice nodes are projected into the image and each is snapped to the
   actual seam crossing by matching an oriented cross template on the seam
   response.
3. cv2.calibrateCamera on (i, j, 0) <-> pixel gives focal length, distortion and
   pose; the lattice is then grown outward with the better model and re-solved,
   rejecting nodes whose reprojection error stays large.
World units are tiles: a node (i, j) is a physical seam crossing."""
import cv2, json, numpy as np
from seams import seam_response
from rooms import mask
from gridfit import TopView, project, W, H

FLAGS = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO |
         cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3)


def lattice_from_top(tv, p):
    top = tv.render(p)
    n = 1024
    t = cv2.resize(top, (n, n), interpolation=cv2.INTER_AREA)
    sy, sx = top.shape[0] / n, top.shape[1] / n
    t = t - t.mean()
    F = np.abs(np.fft.fftshift(np.fft.fft2(t)))
    yy, xx = np.mgrid[0:n, 0:n] - n // 2
    # a tile is 0.1-0.45 camera heights (e.g. 60 cm tiles under a 1.3-6 m mount)
    px_per_unit = n / (top.shape[1] * tv.res)
    rr = np.hypot(xx, yy)
    F[(rr < n / (0.45 * px_per_unit)) | (rr > n / (0.10 * px_per_unit))] = 0
    qy, qx = np.unravel_index(np.argmax(F), F.shape)
    qy -= n // 2; qx -= n // 2
    # lattice direction a is perpendicular... frequency vector points across the seams
    period_px = n / np.hypot(qx, qy)                       # in resized pixels
    ang = np.arctan2(qy * sy, qx * sx)
    period = period_px * np.hypot(np.cos(ang) * sx, np.sin(ang) * sy) * tv.res
    return period, ang


def cross_template(dir_a, dir_b, size):
    """Dark-line cross (as seen by the black-hat response: bright lines) along two image directions."""
    s = int(size) | 1
    tpl = np.zeros((s, s), np.float32)
    c = s // 2
    for d in (dir_a, dir_b):
        d = d / (np.linalg.norm(d) + 1e-9)
        p1 = (int(round(c - d[0] * s)), int(round(c - d[1] * s)))
        p2 = (int(round(c + d[0] * s)), int(round(c + d[1] * s)))
        cv2.line(tpl, p1, p2, 1.0, 2)
    tpl = cv2.GaussianBlur(tpl, (0, 0), 1.0)
    return tpl - tpl.mean()


def snap(resp, fmask, pts, dirs_a, dirs_b, sizes, radius_frac=0.28, min_ncc=0.25):
    out = []
    for (x, y), da, db, sz in zip(pts, dirs_a, dirs_b, sizes):
        if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(sz)) or sz < 14:
            out.append(None); continue
        sz = min(sz, 160)
        r = max(4, int(sz * radius_frac))
        half = int(sz * 0.6) // 2 * 2 + 1
        x0, y0 = int(round(x)), int(round(y))
        if not (half + r < x0 < W - half - r and half + r < y0 < H - half - r):
            out.append(None); continue
        if fmask[y0, x0] == 0:
            out.append(None); continue
        tpl = cross_template(da, db, half)
        patch = resp[y0 - r - half // 2:y0 + r + half // 2 + 1, x0 - r - half // 2:x0 + r + half // 2 + 1]
        if patch.shape[0] < tpl.shape[0] or patch.shape[1] < tpl.shape[1] or patch.std() < 1e-3:
            out.append(None); continue
        res = cv2.matchTemplate(patch, tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx < min_ncc:
            out.append(None); continue
        # sub-pixel parabola fit
        lx, ly = loc
        def sub(a, b, c):
            den = a - 2 * b + c
            return 0.0 if abs(den) < 1e-9 else 0.5 * (a - c) / den
        dx = sub(res[ly, lx - 1], res[ly, lx], res[ly, lx + 1]) if 0 < lx < res.shape[1] - 1 else 0
        dy = sub(res[ly - 1, lx], res[ly, lx], res[ly + 1, lx]) if 0 < ly < res.shape[0] - 1 else 0
        px = x0 - r - half // 2 + lx + dx + tpl.shape[1] // 2
        py = y0 - r - half // 2 + ly + dy + tpl.shape[0] // 2
        out.append((px, py, mx))
    return out


def run(cam, rough):
    img = cv2.imread('data/%s_bg.jpg' % cam)
    resp = seam_response(img).astype(np.float32)
    fmask = cv2.erode(mask(cam), np.ones((9, 9), np.uint8))
    tv = TopView(cam, res=0.006)
    period, ang = lattice_from_top(tv, rough)
    print(cam, 'rough lattice period %.3f units, angle %.1f deg' % (period, np.degrees(ang)))
    ca, sa = np.cos(ang), np.sin(ang)
    ea = np.array([ca, sa]) * period             # across one family of seams
    eb = np.array([-sa, ca]) * period
    # phase: evaluate candidate offsets of the lattice origin, keep the one whose nodes land on seams
    f, k1, k2, pitch, roll = rough
    XYm = tv.XY[(tv.render(rough).ravel() > 0)]
    centre = XYm.mean(0)
    best = None
    for oa in np.linspace(0, 1, 12, endpoint=False):
        for ob in np.linspace(0, 1, 12, endpoint=False):
            idx = np.array([(i, j) for i in range(-6, 7) for j in range(-6, 7)], float)
            XY = centre + (idx[:, :1] + oa) * ea + (idx[:, 1:] + ob) * eb
            uv, z = project(XY, f, k1, k2, pitch, roll)
            ok = np.isfinite(uv).all(1) & (uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H)
            if ok.sum() < 20: continue
            u = uv[ok].astype(int)
            inside = fmask[u[:, 1], u[:, 0]] > 0
            if inside.sum() < 10: continue
            val = cv2.GaussianBlur(resp, (0, 0), 3)[u[inside, 1], u[inside, 0]].mean()
            if best is None or val > best[0]:
                best = (val, oa, ob)
    _, oa, ob = best
    origin = centre + oa * ea + ob * eb

    def predict_rough(ij):
        XY = origin + ij[:, :1] * ea + ij[:, 1:] * eb
        uv, _ = project(XY, f, k1, k2, pitch, roll)
        da, _ = project(XY + 0.15 * ea, f, k1, k2, pitch, roll)
        db, _ = project(XY + 0.15 * eb, f, k1, k2, pitch, roll)
        sa_ = np.linalg.norm(da - uv, axis=1) / 0.15
        sb_ = np.linalg.norm(db - uv, axis=1) / 0.15
        return uv, da - uv, db - uv, np.minimum(sa_, sb_)

    ij = np.array([(i, j) for i in range(-25, 26) for j in range(-25, 26)], float)
    uv, dA, dB, sz = predict_rough(ij)
    snapped = snap(resp, fmask, uv, dB, dA, sz)          # seams run along the other axis
    obj, imgp = [], []
    for (i, j), s in zip(ij, snapped):
        if s is not None:
            obj.append((i, j, 0.0)); imgp.append(s[:2])
    obj, imgp = np.float32(obj), np.float32(imgp)
    print('  rough snap: %d nodes' % len(obj))

    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], np.float64)
    dist = np.zeros(5)
    for it in range(6):
        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera([obj], [imgp], (W, H), K, dist, flags=FLAGS)
        proj, _ = cv2.projectPoints(obj, rvecs[0], tvecs[0], K, dist)
        err = np.linalg.norm(proj.reshape(-1, 2) - imgp, axis=1)
        keep = err < max(3.0, 3 * np.median(err))
        obj, imgp = obj[keep], imgp[keep]
        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera([obj], [imgp], (W, H), K, dist, flags=FLAGS)
        # grow: predict every node with the calibrated model and snap again
        world = np.float32([(i, j, 0) for i in range(-40, 41) for j in range(-40, 41)])
        P, _ = cv2.projectPoints(world, rvecs[0], tvecs[0], K, dist)
        Pa, _ = cv2.projectPoints(world + np.float32([0.15, 0, 0]), rvecs[0], tvecs[0], K, dist)
        Pb, _ = cv2.projectPoints(world + np.float32([0, 0.15, 0]), rvecs[0], tvecs[0], K, dist)
        P, Pa, Pb = P.reshape(-1, 2), Pa.reshape(-1, 2), Pb.reshape(-1, 2)
        # a node is visible only if in front of the camera
        R, _ = cv2.Rodrigues(rvecs[0])
        zc = (world @ R.T + tvecs[0].reshape(1, 3))[:, 2]
        sizes = np.minimum(np.linalg.norm(Pa - P, axis=1), np.linalg.norm(Pb - P, axis=1)) / 0.15
        sizes[zc <= 0] = 0
        snapped = snap(resp, fmask, P, Pb - P, Pa - P, sizes, radius_frac=0.18, min_ncc=0.3)
        new_obj = [w for w, s in zip(world, snapped) if s is not None]
        new_img = [s[:2] for s in snapped if s is not None]
        obj, imgp = np.float32(new_obj), np.float32(new_img)
        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera([obj], [imgp], (W, H), K, dist, flags=FLAGS)
        proj, _ = cv2.projectPoints(obj, rvecs[0], tvecs[0], K, dist)
        err = np.linalg.norm(proj.reshape(-1, 2) - imgp, axis=1)
        print('  iter %d: %d nodes, rms %.2f px, median err %.2f px, f=%.0f, dist=%s'
              % (it, len(obj), rms, np.median(err), K[0, 0], np.round(dist.ravel()[:2], 4)))
    R, _ = cv2.Rodrigues(rvecs[0])
    cam_centre = -R.T @ tvecs[0].ravel()
    print('  camera centre in tile units:', np.round(cam_centre, 3), '-> height %.2f tiles' % abs(cam_centre[2]))
    vis = (img * 0.5).astype(np.uint8)
    for (x, y), e in zip(imgp, err):
        cv2.circle(vis, (int(x), int(y)), 9, (0, 255, 0) if e < 2 else (0, 165, 255), 3)
    world = np.float32([(i, j, 0) for i in range(-40, 41) for j in range(-40, 41)])
    zc = (world @ R.T + tvecs[0].reshape(1, 3))[:, 2]
    P, _ = cv2.projectPoints(world[zc > 0], rvecs[0], tvecs[0], K, dist)
    for x, y in P.reshape(-1, 2):
        if 0 <= x < W and 0 <= y < H:
            cv2.circle(vis, (int(x), int(y)), 3, (255, 80, 255), -1)
    cv2.imwrite('data/%s_lattice.jpg' % cam, cv2.resize(vis, (1280, 720)))
    return dict(K=K.tolist(), dist=dist.ravel().tolist(), rvec=rvecs[0].ravel().tolist(),
                tvec=tvecs[0].ravel().tolist(), rms=float(rms), nodes=int(len(obj)),
                obj=obj.tolist(), img=imgp.tolist())


if __name__ == '__main__':
    import sys
    rough = json.load(open('data/gridfit.json'))
    out = {}
    for cam in sys.argv[1:]:
        p = rough[cam]
        out[cam] = run(cam, (p['f'], p['k1'], p['k2'], p['pitch'], p['roll']))
    json.dump(out, open('data/lattice_%s.json' % '_'.join(sys.argv[1:]), 'w'))
