import json, numpy as np
from person3d import Camera, place
from fusion2 import build, fuse, overlap, app_dist, time_overlap, REG, filter_people
calib = json.load(open('data/calib_final.json'))
cams = {c: Camera(c, calib) for c in ('cam1', 'cam2')}
z = dict(np.load('data/clip/dets25.npz'))
dets = {c: z[c] for c in ('cam1', 'cam2')}
feats = {c: z[c + '_feat'] for c in ('cam1', 'cam2')}
per_cam, _ = build(cams, dets, feats)
items = per_cam['cam1'] + per_cam['cam2']

def item_of(cam, T, k):
    idx = np.nonzero(np.abs(dets[cam][:, 0] - T) < 1e-3)[0]
    di = int(idx[k])
    for n, it in enumerate(items):
        if it['cam'] == cam and di in set(int(x) for x in it['det']):
            return n, di
    return None, di

def show(name, cam, T, k):
    n, di = item_of(cam, T, k)
    if n is None:
        P = place(cams, REG, {cam: dets[cam][di:di + 1]})[cam]
        keep = filter_people(cams, {cam: dets[cam][di:di + 1]}, {cam: P})[cam][0]
        print('%-22s %s t=%.0f d%d: NOT IN ANY TRACK (passes filter: %s, vis %s, xy %s)' % (name, cam, T, k, keep, P['vis'][0], np.round(P['xy'][0], 2)))
        return None
    it = items[n]
    print('%-22s %s t=%.0f d%d: item %2d  %.1f-%.1f s (%d dets)  h=%s  start xy %s end xy %s' %
          (name, cam, T, k, n, it['t'][0], it['t'][-1], len(it['t']), '%.2f' % it['h'] if np.isfinite(it['h']) else '-',
           np.round(it['xy'][0], 2), np.round(it['xy'][-1], 2)))
    return n

W1 = show('woman cam1', 'cam1', 20, 1); W2 = show('woman cam2', 'cam2', 20, 0); W3 = show('woman cam1', 'cam1', 40, 2)
B1 = show('bald cam1', 'cam1', 20, 2); B2 = show('bald cam2', 'cam2', 20, 1); B3 = show('bald cam1', 'cam1', 40, 1)
B4 = show('bald cam2', 'cam2', 40, 2); B5 = show('bald cam1', 'cam1', 50, 0)
M1 = show('blue man cam1', 'cam1', 20, 0); M2 = show('blue man cam2', 'cam2', 40, 1); M3 = show('blue man cam2', 'cam2', 50, 0)

def pair(label, i, j):
    if i is None or j is None:
        print('%-28s missing item' % label); return
    a, b = items[i], items[j]
    ov = time_overlap(a, b)
    d = overlap(a, b)
    ta, tb = np.round(a['t'], 2), np.round(b['t'], 2)
    common, ia, ib = np.intersect1d(ta, tb, return_indices=True)
    dd = np.linalg.norm(a['xy'][ia] - b['xy'][ib], axis=1) if len(common) else np.array([np.nan])
    print('%-28s overlap %.1fs common %d  dist median %s p10 %.2f p90 %.2f  app %.2f  gap %.1fs  end->start dist %.2f'
          % (label, ov, len(common), '%.2f' % d if d is not None else '-', np.nanpercentile(dd, 10), np.nanpercentile(dd, 90),
             app_dist(a['app'], b['app']), b['t'][0] - a['t'][-1], np.linalg.norm(b['xy'][0] - a['xy'][-1])))

pair('woman cam1@20 x cam2@20', W1, W2)
pair('woman cam1@20 -> cam1@40', W1, W3)
pair('bald cam1@20 x cam2@20', B1, B2)
pair('bald cam2@20 -> cam2@40', B2, B4)
pair('bald cam1@20 -> cam1@50', B1, B5)
pair('bald cam2@40 x cam1@50', B4, B5)
pair('blue cam2@40 -> cam2@50', M2, M3)
