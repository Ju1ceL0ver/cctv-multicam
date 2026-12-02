"""Review video: cam1 | cam2 | floor plan, one colour + number per person on all three."""
import cv2, json, numpy as np, sys
from fusion import to_common, track_floor, fuse
from topview import render

STEP, FPS = 5, 25.0


def track_with_index(t, xy):
    trs = track_floor(t, xy)
    out = []
    for tr in trs:
        idx = []
        for (tt, x, y) in tr:
            k = np.nonzero(np.isclose(t, tt) & np.isclose(xy[:, 0], x) & np.isclose(xy[:, 1], y))[0]
            idx.append(int(k[0]) if len(k) else -1)
        out.append((tr, idx))
    return out


def main(clip, dets_path, out_path, t_offset=0.0):
    calib = json.load(open('data/calib_final.json')); reg = json.load(open('data/cam1_to_cam2.json'))
    det = dict(np.load(dets_path))
    trk, idxmap = {}, {}
    for cam in ('cam1', 'cam2'):
        d = det[cam]
        xy = to_common(cam, d[:, 1:3], calib, reg)
        ti = track_with_index(d[:, 0], xy)
        trk[cam] = [tr for tr, _ in ti]
        idxmap[cam] = ti
    people, _ = fuse(trk)
    # detection -> person id: match each person's trajectory points back to camera detections
    label = {cam: {} for cam in ('cam1', 'cam2')}
    for pid, p in enumerate(people):
        keys = set(np.round(p['traj'][:, 0], 2))
        for cam in ('cam1', 'cam2'):
            for tr, idx in idxmap[cam]:
                if len(keys & set(np.round(tr[:, 0], 2))) >= max(1, 0.5 * len(tr)):
                    # the tracklet is part of this person only if its points lie on the fused trajectory
                    tt = np.round(tr[:, 0], 2)
                    pt = {round(r[0], 2): r[1:] for r in p['traj']}
                    dd = [np.linalg.norm(pt[k] - tr[i, 1:]) for i, k in enumerate(tt) if k in pt]
                    if dd and np.median(dd) < 0.7:
                        for k in idx:
                            if k >= 0:
                                label[cam][k] = pid
    rng = np.random.RandomState(3)
    colors = [tuple(int(c) for c in rng.randint(60, 255, 3)) for _ in range(len(people) + 1)]
    ext = (-3.0, 7.5, -3.5, 13.5)
    plan, _, _ = render('cam2', calib, ext)
    plan1, m1, _ = render('cam1', calib, ext, A=np.eye(2) if reg['rotation_deg'] == 0 else -np.eye(2), T=np.array(reg['T_m']))
    plan = np.where((plan.sum(2) == 0)[..., None], plan1, plan)
    plan = (plan * 0.55).astype(np.uint8)
    res = 0.02
    def to_px(x, y):
        return int((x - ext[0]) / res), int((ext[3] - y) / res)
    caps = {cam: cv2.VideoCapture(clip % cam) for cam in ('cam1', 'cam2')}
    ph = 720; pw = int(plan.shape[1] * ph / plan.shape[0])
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), 5, (640 + pw, 720))
    k = 0
    while True:
        frames = {}
        for cam, cap in caps.items():
            ok, fr = cap.read()
            if not ok:
                frames = None; break
            frames[cam] = fr
        if frames is None:
            break
        if k % STEP == 0:
            t = k / FPS + t_offset
            panes = []
            for cam in ('cam1', 'cam2'):
                fr = frames[cam].copy()
                d = det[cam]
                for i in np.nonzero(np.isclose(d[:, 0], t))[0]:
                    pid = label[cam].get(int(i))
                    col = colors[pid] if pid is not None else (128, 128, 128)
                    x1, y1, x2, y2 = d[i, 3:7].astype(int)
                    cv2.rectangle(fr, (x1, y1), (x2, y2), col, 5)
                    cv2.putText(fr, str(pid) if pid is not None else '?', (x1, max(40, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 2.2, col, 6)
                cv2.putText(fr, cam, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 255, 255), 6)
                panes.append(cv2.resize(fr, (640, 360)))
            left = np.vstack(panes)
            pl = plan.copy()
            for pid, p in enumerate(people):
                tr = p['traj']
                past = tr[tr[:, 0] <= t + 1e-6]
                if len(past) > 1:
                    pts = np.array([to_px(x, y) for _, x, y in past[-60:]], np.int32)
                    cv2.polylines(pl, [pts], False, colors[pid], 3)
                now = tr[np.isclose(tr[:, 0], t)]
                if len(now):
                    cx, cy = to_px(now[0, 1], now[0, 2])
                    cv2.circle(pl, (cx, cy), 12, colors[pid], -1)
                    cv2.putText(pl, str(pid), (cx + 14, cy), cv2.FONT_HERSHEY_SIMPLEX, 1.1, colors[pid], 3)
            pl = cv2.resize(pl, (pw, ph))
            cv2.putText(pl, 't=%.1fs' % (t - t_offset), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            vw.write(np.hstack([left, pl]))
        k += 1
    vw.release()
    print('people', len(people), '-> wrote', out_path)


if __name__ == '__main__':
    main('data/clip/%s_155236.mp4', 'data/clip/dets.npz', 'data/clip/review_155236.mp4')
