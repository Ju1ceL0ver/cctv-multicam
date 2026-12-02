"""Review video for fusion2: cam1 | cam2 | floor plan, one colour + number per person."""
import cv2, json, sys, numpy as np
from person3d import Camera
from fusion2 import build, fuse, REG, DOOR
from topview import render

OUT_FPS = 10


def main(clip, dets_path, out_path, sheet_path):
    calib = json.load(open('data/calib_final.json'))
    cams = {c: Camera(c, calib) for c in ('cam1', 'cam2')}
    z = dict(np.load(dets_path))
    dets = {c: z[c] for c in ('cam1', 'cam2')}
    feats = {c: z[c + '_feat'] for c in ('cam1', 'cam2')}
    per_cam, _ = build(cams, dets, feats)
    segs, people, _ = fuse(per_cam)
    items = per_cam['cam1'] + per_cam['cam2']
    label = {'cam1': {}, 'cam2': {}}
    seg_owner = {}
    for pid, p in enumerate(people):
        for s in p['segments']:
            seg_owner[s] = pid
    for si, s in enumerate(segs):
        for m in s['members']:
            it = items[m]
            for di in it['det']:
                label[it['cam']][int(di)] = seg_owner[si]
    base = [(0, 90, 255), (255, 200, 0), (60, 220, 60), (255, 60, 200), (0, 230, 255), (200, 120, 255), (255, 255, 255),
            (40, 160, 255), (180, 255, 120), (120, 120, 255)]
    colors = [base[i % len(base)] for i in range(len(people) + 1)]

    ext = (-4.0, 6.5, -6.0, 12.0)
    res = 0.02
    plan2, m2, _ = render('cam2', calib, ext)
    M = np.array(REG['M'])
    plan1, m1, _ = render('cam1', calib, ext, A=M[:, :2], T=M[:, 2])
    plan = np.where((plan2.sum(2) == 0)[..., None], plan1, plan2)
    plan = (plan * 0.5).astype(np.uint8)

    def to_px(x, y):
        return int((x - ext[0]) / res), int((ext[3] - y) / res)

    cv2.line(plan, to_px(*DOOR['door_a']), to_px(*DOOR['door_b']), (0, 220, 255), 8)
    cv2.putText(plan, 'door', to_px(*DOOR['door_b']), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 220, 255), 3)
    for cam in ('cam1', 'cam2'):
        c = cams[cam].C[:2] * 0.26
        if cam == 'cam1':
            from person3d import map_cam1
            c = map_cam1(c.reshape(1, 2), REG)[0]
        cv2.drawMarker(plan, to_px(*c), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 40, 4)
        cv2.putText(plan, cam, (to_px(*c)[0] + 20, to_px(*c)[1]), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)

    ph = 720
    pw = int(plan.shape[1] * ph / plan.shape[0])
    caps = {c: cv2.VideoCapture(clip % c) for c in ('cam1', 'cam2')}
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), OUT_FPS, (640 + pw, 720))
    step = int(round(25 / OUT_FPS))
    sheet = []
    k = 0
    while True:
        frames = {}
        for c, cap in caps.items():
            ok, fr = cap.read()
            if not ok:
                frames = None; break
            frames[c] = fr
        if frames is None:
            break
        if k % step == 0:
            t = k / 25.0
            panes = []
            for c in ('cam1', 'cam2'):
                fr = frames[c]
                d = dets[c]
                for i in np.nonzero(np.abs(d[:, 0] - t) < 1e-3)[0]:
                    pid = label[c].get(int(i))
                    col = colors[pid] if pid is not None else (110, 110, 110)
                    x1, y1, x2, y2 = d[i, 1:5].astype(int)
                    cv2.rectangle(fr, (x1, y1), (x2, y2), col, 6 if pid is not None else 2)
                    if pid is not None:
                        cv2.putText(fr, str(pid), (x1, max(50, y1 - 12)), cv2.FONT_HERSHEY_SIMPLEX, 2.4, col, 7)
                cv2.putText(fr, c, (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 2.8, (255, 255, 255), 7)
                panes.append(cv2.resize(fr, (640, 360)))
            pl = plan.copy()
            for pid, p in enumerate(people):
                past = p['t'] <= t + 1e-6
                if past.sum() > 1:
                    pts = np.array([to_px(*q) for q in p['xy'][past][-250:]], np.int32)
                    cv2.polylines(pl, [pts], False, colors[pid], 4)
                now = np.nonzero(np.abs(p['t'] - t) < 0.021)[0]
                if len(now):
                    cx, cy = to_px(*p['xy'][now[0]])
                    cv2.circle(pl, (cx, cy), 16, colors[pid], -1)
                    cv2.putText(pl, str(pid), (cx + 18, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.6, colors[pid], 4)
            pl = cv2.resize(pl, (pw, ph))
            cv2.putText(pl, 't=%.1fs' % t, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
            frame = np.hstack([np.vstack(panes), pl])
            vw.write(frame)
            if k % (25 * 10) == 0:
                sheet.append(cv2.resize(frame, (frame.shape[1] // 2, 360)))
        k += 1
    vw.release()
    rows = [np.hstack(sheet[i:i + 2]) for i in range(0, len(sheet) - 1, 2)]
    cv2.imwrite(sheet_path, np.vstack(rows))
    print('people', len(people), '->', out_path, sheet_path)


if __name__ == '__main__':
    main('data/clip/%s_155236.mp4', 'data/clip/dets25.npz', 'data/clip/review2.mp4', 'data/clip/review2_sheet.jpg')
