"""Calibrate a camera by making the floor tiles a perfect square lattice.

For candidate intrinsics/orientation the floor is resampled into a top view
(camera height = 1 unit) and the seam response is Fourier-transformed: a
correct model turns the seams into one uniform square lattice with sharp
spectral peaks; wrong focal length, tilt or distortion bends and stretches it
and the peaks smear. Uses every seam pixel, so faint seams count and random
scratches (not periodic) do not."""
import cv2, json, numpy as np
from scipy.optimize import minimize
from seams import seam_response
from rooms import mask

W, H = 2560, 1440
C = np.array([W / 2.0, H / 2.0])
S = W / 2.0


def rot(pitch, roll):
    B = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    cp, sp = np.cos(pitch), np.sin(pitch)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    cr, sr = np.cos(roll), np.sin(roll)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Rz @ Rx @ B


def project(XY, f, k1, k2, pitch, roll):
    """Floor points (camera at height 1 above origin) -> distorted pixels."""
    P = np.concatenate([XY, -np.ones((len(XY), 1))], 1)          # camera centre at (0,0,1)
    c = P @ rot(pitch, roll).T
    z = c[:, 2]
    u = c[:, :2] / np.where(z > 1e-6, z, np.nan)[:, None]
    r2 = ((u * f) / S) ** 2
    r2 = r2.sum(1, keepdims=True)
    d = u * f * (1 + k1 * r2 + k2 * r2 ** 2)
    return C + d, z


class TopView:
    def __init__(self, cam, extent=(-3.0, 3.0, 0.2, 6.0), res=0.012):
        img = cv2.imread('data/%s_bg.jpg' % cam)
        self.resp = seam_response(img).astype(np.float32)
        m = cv2.GaussianBlur(mask(cam).astype(np.float32) / 255, (0, 0), 12)
        self.resp *= m
        x0, x1, y0, y1 = extent
        xs = np.arange(x0, x1, res, dtype=np.float32)
        ys = np.arange(y0, y1, res, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys[::-1])
        self.XY = np.stack([gx.ravel(), gy.ravel()], 1)
        self.shape = gx.shape
        self.res = res

    def render(self, p):
        uv, z = project(self.XY, *p)
        mx = uv[:, 0].reshape(self.shape).astype(np.float32)
        my = uv[:, 1].reshape(self.shape).astype(np.float32)
        bad = ~np.isfinite(mx) | ~np.isfinite(my)
        mx[bad] = -1; my[bad] = -1
        return cv2.remap(self.resp, mx, my, cv2.INTER_LINEAR, borderValue=0)

    def score(self, p, detail=False):
        top = self.render(p)
        if top.max() <= 0:
            return 0.0
        n = 512
        t = cv2.resize(top, (n, n), interpolation=cv2.INTER_AREA) if top.shape != (n, n) else top
        t = t - t.mean()
        F = np.abs(np.fft.fftshift(np.fft.fft2(t)))
        F[n // 2 - 3:n // 2 + 4, n // 2 - 3:n // 2 + 4] = 0
        # square lattice: strongest peak q; its 90-degree rotation must also be strong
        yy, xx = np.mgrid[0:n, 0:n] - n // 2
        rr = np.hypot(xx, yy)
        ring = (rr > 6) & (rr < n // 4)
        Fr = np.where(ring, F, 0)
        k = np.argmax(Fr)
        qy, qx = np.unravel_index(k, F.shape)
        qy -= n // 2; qx -= n // 2
        oy, ox = qx, -qy
        def peak(y, x):
            y += n // 2; x += n // 2
            if 2 <= y < n - 2 and 2 <= x < n - 2:
                return F[y - 2:y + 3, x - 2:x + 3].max()
            return 0.0
        a, b = Fr.max(), peak(oy, ox)
        base = np.median(F[ring]) + 1e-6
        s = float(np.sqrt(a * b) / base)
        if detail:
            return s, (qx, qy), top
        return s


def optimise(cam):
    tv = TopView(cam)
    best = []
    for f in np.linspace(0.45, 1.2, 9) * W:
        for k1 in (0.0, -0.08, -0.16, -0.24):
            for pitch in np.radians(np.arange(15, 70, 3)):
                for roll in np.radians((-3, 0, 3)):
                    p = (f, k1, 0.0, pitch, roll)
                    best.append((tv.score(p), p))
    best.sort(key=lambda x: -x[0])
    print(cam, 'grid top:', ['%.1f f=%.0f k1=%.2f pitch=%.0f roll=%.0f' % (s, p[0], p[1], np.degrees(p[3]), np.degrees(p[4])) for s, p in best[:4]])
    sols = []
    for s0, p0 in best[:6]:
        x0 = np.array([p0[0] / W, p0[1], p0[3], p0[4]])
        fun = lambda x: -tv.score((x[0] * W, x[1], 0.0, x[2], x[3]))
        r = minimize(fun, x0, method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-3, maxiter=400,
                     initial_simplex=[x0, x0 + [0.05, 0, 0, 0], x0 + [0, 0.04, 0, 0], x0 + [0, 0, 0.03, 0], x0 + [0, 0, 0, 0.02]]))
        sols.append((-r.fun, (r.x[0] * W, r.x[1], 0.0, r.x[2], r.x[3])))
    sols.sort(key=lambda x: -x[0])
    for s, p in sols[:3]:
        print('  refined %.1f f=%.0f k1=%.3f pitch=%.2f roll=%.2f' % (s, p[0], p[1], np.degrees(p[3]), np.degrees(p[4])))
    s, q, top = tv.score(sols[0][1], detail=True)
    v = np.clip(top * 10, 0, 255).astype(np.uint8)
    cv2.imwrite('data/%s_top.jpg' % cam, cv2.resize(v, (800, int(800 * v.shape[0] / v.shape[1]))))
    return sols[0][1]


if __name__ == '__main__':
    import sys, time
    out = {}
    for cam in sys.argv[1:] or ('cam2', 'cam1'):
        t = time.time()
        p = optimise(cam)
        out[cam] = dict(zip(('f', 'k1', 'k2', 'pitch', 'roll'), map(float, p)))
        print('  %.0fs' % (time.time() - t))
    json.dump(out, open('data/gridfit.json', 'w'), indent=1)
