"""Every frame of the synced clip, both cameras: box, score, foot and head pixel
from the mask, and a cheap clothing descriptor (Lab mean/std of head, torso, legs
thirds of the silhouette) for appearance matching across gaps and cameras."""
import cv2, sys, time, numpy as np
from ultralytics import YOLO

FPS = 25.0


def describe(frame, poly, box):
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    if x2 - x1 < 4 or y2 - y1 < 12:
        return np.zeros(18, np.float32)
    crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2LAB).astype(np.float32)
    m = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(m, [(poly - [x1, y1]).astype(np.int32)], 1)
    h = y2 - y1
    out = []
    for a, b in ((0.0, 0.2), (0.2, 0.55), (0.55, 0.95)):
        part = crop[int(a * h):int(b * h)]
        mm = m[int(a * h):int(b * h)].astype(bool)
        px = part[mm] if mm.sum() > 20 else part.reshape(-1, 3)
        out += list(px.mean(0)) + list(px.std(0))
    return np.array(out, np.float32)


def run(cam, model, limit=0):
    cap = cv2.VideoCapture('data/clip/%s_155236.mp4' % cam)
    rows, feats, k, t0 = [], [], 0, time.time()
    while True:
        ok, fr = cap.read()
        if not ok or (limit and k >= limit):
            break
        r = model.predict(fr, imgsz=1280, conf=0.30, classes=[0], device='mps', verbose=False, retina_masks=False)[0]
        if r.boxes is not None and len(r.boxes):
            B = r.boxes.xyxy.cpu().numpy(); S = r.boxes.conf.cpu().numpy()
            polys = r.masks.xy if r.masks is not None else [None] * len(B)
            for i, (x1, y1, x2, y2) in enumerate(B):
                p = polys[i] if i < len(polys) else None
                if p is None or len(p) < 4:
                    p = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
                ymax, ymin = p[:, 1].max(), p[:, 1].min()
                band = 0.05 * (ymax - ymin)
                foot = p[p[:, 1] >= ymax - band].mean(0)
                head = p[p[:, 1] <= ymin + band].mean(0)
                rows.append((k / FPS, x1, y1, x2, y2, S[i], foot[0], ymax, head[0], ymin))
                feats.append(describe(fr, p, (x1, y1, x2, y2)))
        k += 1
        if k % 250 == 0:
            print(cam, k, 'frames %.1f fps' % (k / (time.time() - t0)), flush=True)
    return np.array(rows, np.float32), np.array(feats, np.float32)


if __name__ == '__main__':
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    model = YOLO('data/student_n_v1.pt', task='segment')
    out = {}
    for cam in ('cam1', 'cam2'):
        d, f = run(cam, model, limit)
        out[cam] = d; out[cam + '_feat'] = f
        print(cam, 'detections', len(d), flush=True)
    np.savez('data/clip/dets25%s.npz' % ('_smoke' if limit else ''), **out)
