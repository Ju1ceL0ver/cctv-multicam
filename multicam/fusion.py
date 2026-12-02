"""People on the shared floor plan: per-camera floor tracks, cross-camera merge,
gap stitching. Positions in metres in cam2's floor frame.

Tracking on the floor rather than in the image is the point: a step of 0.3 m is
a step of 0.3 m everywhere, whereas in the image it is 60 px near the camera and
8 px at the entrance, which is what makes image-space gating fragile."""
import json, numpy as np
from scipy.optimize import linear_sum_assignment
from crosscheck import to_floor
from topview import UNIT


def to_common(cam, px, calib, reg):
    xy = to_floor(px, calib[cam]) * UNIT
    if cam == 'cam1':
        A = np.eye(2) if reg['rotation_deg'] == 0 else -np.eye(2)
        xy = (A @ xy.T).T + np.array(reg['T_m'])
    return xy


def track_floor(t, xy, dt=0.2, gate=0.8, max_miss=1.0):
    """Constant-velocity nearest-neighbour tracker on the floor."""
    tracks = []                       # each: dict(pts=[(t,x,y)], v=np.array)
    active = []
    for tt in np.unique(t):
        idx = np.nonzero(np.isclose(t, tt))[0]
        P = xy[idx]
        preds = []
        for a in active:
            tr = tracks[a]
            lt, lx, ly = tr['pts'][-1]
            preds.append(np.array([lx, ly]) + tr['v'] * (tt - lt))
        used = set()
        still = []
        if active and len(P):
            D = np.linalg.norm(np.array(preds)[:, None] - P[None], axis=2)
            r, c = linear_sum_assignment(D)
            for i, j in zip(r, c):
                a = active[i]
                gap = tt - tracks[a]['pts'][-1][0]
                if D[i, j] <= gate + 0.8 * gap:
                    lt, lx, ly = tracks[a]['pts'][-1]
                    v = (P[j] - [lx, ly]) / max(gap, 1e-3)
                    tracks[a]['v'] = 0.6 * tracks[a]['v'] + 0.4 * np.clip(v, -2.5, 2.5)
                    tracks[a]['pts'].append((tt, *P[j])); used.add(j); still.append(a)
        for a in active:
            if a not in still and tt - tracks[a]['pts'][-1][0] <= max_miss:
                still.append(a)
        for j in range(len(P)):
            if j not in used:
                tracks.append({'pts': [(tt, *P[j])], 'v': np.zeros(2)}); still.append(len(tracks) - 1)
        active = still
    return [np.array(tr['pts']) for tr in tracks if len(tr['pts']) >= 3]


def overlap_distance(a, b):
    ta, tb = np.round(a[:, 0], 2), np.round(b[:, 0], 2)
    common, ia, ib = np.intersect1d(ta, tb, return_indices=True)
    if len(common) < 5:
        return None, 0
    return np.median(np.linalg.norm(a[ia, 1:] - b[ib, 1:], axis=1)), len(common)


class DSU:
    def __init__(self, n): self.p = list(range(n))
    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]; i = self.p[i]
        return i
    def union(self, a, b): self.p[self.find(a)] = self.find(b)


def fuse(tracks_by_cam, same_person_m=0.6, max_gap_s=8.0, speed=1.6, slack=0.9):
    items = [(cam, tr) for cam, trs in tracks_by_cam.items() for tr in trs]
    dsu = DSU(len(items))
    # 1) same moment, same place, different cameras -> same person
    cross = 0
    for i, (ci, a) in enumerate(items):
        for j in range(i + 1, len(items)):
            cj, b = items[j]
            if ci == cj:
                continue
            d, n = overlap_distance(a, b)
            if d is not None and d < same_person_m:
                dsu.union(i, j); cross += 1
    groups = {}
    for i in range(len(items)):
        groups.setdefault(dsu.find(i), []).append(i)
    # merged trajectory per group: average positions at shared times
    merged = []
    for g in groups.values():
        pts = np.concatenate([items[i][1] for i in g])
        pts = pts[np.argsort(pts[:, 0])]
        tt = np.round(pts[:, 0], 2)
        uniq = np.unique(tt)
        traj = np.array([[u, *pts[tt == u, 1:].mean(0)] for u in uniq])
        merged.append({'traj': traj, 'cams': sorted({items[i][0] for i in g})})
    # 2) stitch across gaps: end of one to the start of another, reachable on foot
    merged.sort(key=lambda m: m['traj'][0, 0])
    starts = np.array([m['traj'][0, 0] for m in merged]); ends = np.array([m['traj'][-1, 0] for m in merged])
    cost, pairs = [], []
    for i, m in enumerate(merged):
        for j, n in enumerate(merged):
            gap = starts[j] - ends[i]
            if i == j or gap <= 0 or gap > max_gap_s:
                continue
            dist = np.linalg.norm(n['traj'][0, 1:] - m['traj'][-1, 1:])
            if dist <= speed * gap + slack:
                pairs.append((i, j)); cost.append(dist / (speed * gap + slack) + 0.05 * gap)
    link = {}
    taken_src, taken_dst = set(), set()
    for k in np.argsort(cost):
        i, j = pairs[k]
        if i in taken_src or j in taken_dst:
            continue
        link[i] = j; taken_src.add(i); taken_dst.add(j)
    chains, seen = [], set()
    for i in range(len(merged)):
        if i in taken_dst or i in seen:
            continue
        chain = [i]
        while chain[-1] in link:
            chain.append(link[chain[-1]])
        seen.update(chain)
        chains.append(chain)
    people = []
    for chain in chains:
        traj = np.concatenate([merged[c]['traj'] for c in chain])
        people.append({'traj': traj, 'cams': sorted({c for k in chain for c in merged[k]['cams']}), 'pieces': len(chain)})
    return people, cross


if __name__ == '__main__':
    calib = json.load(open('data/calib_final.json')); reg = json.load(open('data/cam1_to_cam2.json'))
    det = dict(np.load('data/clip/dets.npz'))
    trk = {}
    for cam in ('cam1', 'cam2'):
        d = det[cam]
        xy = to_common(cam, d[:, 1:3], calib, reg)
        trk[cam] = track_floor(d[:, 0], xy)
        print(cam, len(trk[cam]), 'floor tracklets')
    people, cross = fuse(trk)
    dur = sorted([p['traj'][-1, 0] - p['traj'][0, 0] for p in people], reverse=True)
    print('cross-camera merges: %d; people: %d; longest durations (s): %s' % (cross, len(people), [round(x, 1) for x in dur[:8]]))
    print('pieces per person (top):', sorted([p['pieces'] for p in people], reverse=True)[:8])
