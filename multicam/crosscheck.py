"""Cross-camera consistency from people: the decisive test of the calibration.

Detect people in a synced clip on both cameras, drop each foot point onto the
floor with that camera's calibration, and find the transform between the two
floor frames from simultaneous positions. Both frames are anchored on tile
crossings, so if the calibrations are right the translation must come out as a
whole number of tiles on each axis, and matched people must coincide."""
import cv2, json, numpy as np, time
from ultralytics import YOLO

FPS = 25.0
STEP = 5


def detect(path, model):
    cap = cv2.VideoCapture(path)
    out, k = [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if k % STEP == 0:
            r = model.predict(fr, imgsz=1280, conf=0.4, classes=[0], device='mps', verbose=False, retina_masks=False)[0]
            if r.boxes is not None and len(r.boxes):
                b = r.boxes.xyxy.cpu().numpy()
                for i, (x1, y1, x2, y2) in enumerate(b):
                    foot = ((x1 + x2) / 2, y2)
                    if r.masks is not None and i < len(r.masks.xy) and len(r.masks.xy[i]) > 3:
                        poly = r.masks.xy[i]
                        low = poly[poly[:, 1] > poly[:, 1].max() - 0.06 * (y2 - y1)]
                        foot = (float(low[:, 0].mean()), float(poly[:, 1].max()))
                    out.append((k / FPS, float(foot[0]), float(foot[1]), float(x1), float(y1), float(x2), float(y2)))
        k += 1
    return np.array(out)


def to_floor(px, p):
    K, dist = np.array(p['K']), np.array(p['dist'])
    R, _ = cv2.Rodrigues(np.array(p['rvec'])); tv = np.array(p['tvec'])
    n = cv2.undistortPoints(px.reshape(-1, 1, 2).astype(np.float64), K, dist).reshape(-1, 2)
    C = -R.T @ tv
    rays = np.c_[n, np.ones(len(n))] @ R
    lam = -C[2] / rays[:, 2]
    return C[None, :2] + lam[:, None] * rays[:, :2]


if __name__ == '__main__':
    calib = json.load(open('data/calib_final.json'))
    model = YOLO('data/student_n_v1.pt', task='segment')
    det = {}
    for cam in ('cam1', 'cam2'):
        t = time.time()
        det[cam] = detect('data/clip/%s_155236.mp4' % cam, model)
        print(cam, len(det[cam]), 'detections in %.0fs' % (time.time() - t))
    np.savez('data/clip/dets.npz', **det)
