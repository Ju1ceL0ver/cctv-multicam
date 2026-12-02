import cv2, json, numpy as np
from person3d import Camera, place
from topview import UNIT
calib = json.load(open('data/calib_final.json'))
cams = {c: Camera(c, calib) for c in ('cam1', 'cam2')}
z = dict(np.load('data/clip/dets25.npz'))
T = 40.0
tiles = []
for cam in ('cam1', 'cam2'):
    d = z[cam]
    idx = np.nonzero(np.abs(d[:, 0] - T) < 1e-3)[0]
    P = place(cams, {'rotation_deg': 0, 'T_m': [0.54, 7.61]}, {cam: d[idx]})[cam]
    cap = cv2.VideoCapture('data/clip/%s_155236.mp4' % cam)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(T * 25)); ok, fr = cap.read()
    own = cams[cam].on_plane(d[idx, 6:8]) * UNIT
    for k, i in enumerate(idx):
        x1, y1, x2, y2 = d[i, 1:5]
        print('%s det%-2d box(%4.0f,%4.0f,%4.0f,%4.0f) score %.2f foot(%4.0f,%4.0f) vis=%d h=%s  common xy=(%.2f, %.2f)  own-foot=(%.2f,%.2f)'
              % (cam, k, x1, y1, x2, y2, d[i, 5], d[i, 6], d[i, 7], P['vis'][k],
                 '%.2f' % P['h'][k] if np.isfinite(P['h'][k]) else '  - ', P['xy'][k][0], P['xy'][k][1], own[k][0], own[k][1]))
        cv2.rectangle(fr, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 4)
        cv2.putText(fr, '%s%d' % (cam[-1], k), (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 5)
    tiles.append(cv2.resize(fr, (1280, 720)))
cv2.imwrite('data/clip/t40.jpg', np.vstack(tiles))
