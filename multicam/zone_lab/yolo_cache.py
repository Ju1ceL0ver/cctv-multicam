"""01.11: yolo26x-seg people on the /doorside stretches, written in the dsc_cache format (lab2.load reads it).

Rows: k, conf, box x1 y1 x2 y2 (1280x720), four zero offsets (yolo has no motion heads), mask x0 y0 w h bit offset;
masks at stride 4 on 1280x736 like doorseg_c. GPU, night only.
usage (venv_sam3): python yolo_cache.py OUT_DIR [model.pt] [imgsz]"""
import glob
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLO

D = os.path.join('..', 'data')
H4, W4 = 184, 320


def main(out, weights='yolo26x-seg.pt', imgsz=1280):
    os.makedirs(out, exist_ok=True)
    model = YOLO(weights)
    for f in sorted(glob.glob(os.path.join(D, 'door_v2', 'dsc_cache', '*.npz'))):
        tag = os.path.basename(f)[:-4]
        dst = os.path.join(out, tag + '.npz')
        if os.path.exists(dst):
            continue
        cap = cv2.VideoCapture(os.path.join(D, 'sam31_door', tag, 'cam1', 'video.mp4'))
        rows, bits, off, k = [], [], 0, 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            fr = cv2.resize(fr, (1280, 720), interpolation=cv2.INTER_AREA)
            r = model.predict(fr, imgsz=imgsz, classes=[0], conf=.25, retina_masks=True, verbose=False)[0]
            if r.masks is not None:
                ms = r.masks.data.cpu().numpy() > .5
                for i, (b, c) in enumerate(zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())):
                    m = np.zeros((736, 1280), bool); m[:720] = ms[i][:720, :1280]
                    m4 = m.reshape(H4, 4, W4, 4).mean((1, 3)) > .5
                    ys, xs = np.nonzero(m4)
                    if not len(ys):
                        continue
                    x0, y0 = xs.min(), ys.min(); w, h = xs.max() - x0 + 1, ys.max() - y0 + 1
                    p = np.packbits(m4[y0:y0 + h, x0:x0 + w].ravel())
                    rows.append([k, float(c)] + [float(v) for v in b] + [0, 0, 0, 0, x0, y0, w, h, off])
                    bits.append(p); off += len(p)
            k += 1
        np.savez_compressed(dst, rows=np.array(rows, np.float32).reshape(-1, 15),
                            bits=np.concatenate(bits) if bits else np.zeros(0, np.uint8))
        print(tag, k, len(rows), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], *(sys.argv[2:3] or []), *([int(sys.argv[3])] if len(sys.argv) > 3 else []))
