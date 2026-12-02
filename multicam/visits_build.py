"""Offline visit candidates from completed raw windows, with explicit coverage gaps.

Door anchors require an unambiguous time + floor match. Missing or ambiguous anchors
remain missing; presence in a 10-minute window is never called a complete visit.
usage: visits_build.py DAY [--no-media]
"""
import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import visit_traj
from storage import atomic_json, read_json

ROOT = Path(__file__).resolve().parent
TAG = 'yolo26x-seg'


def clock(s):
    """Seconds on the day's local wall clock, independent of the host's timezone."""
    d = datetime.fromisoformat(s)
    return d.hour * 3600 + d.minute * 60 + d.second + d.microsecond / 1e6


def load_windows(day, root=ROOT, clip=None):
    out, coverage = [], []
    for path in sorted((root / 'data/raw_clips').glob('*/people_%s.json' % TAG)):
        if (clip and clip != path.parent.name) or (not clip and path.parent.name.startswith('cam2_pilot_')):
            continue
        data = read_json(path, {})
        if clip and (path.parent / 'visit_roles_repaired.json').is_file():
            repaired = read_json(path.parent / 'people_repaired.json', {})
            repaired_roles = read_json(path.parent / 'visit_roles_repaired.json', {})
            if (repaired.get('repairs') and repaired['repairs'] == repaired_roles.get('repairs')
                    and repaired.get('association') == data.get('association') == repaired_roles.get('association')):
                data = repaired
        if not str(data.get('start', '')).replace('-', '').startswith(day):
            continue
        base = clock(data['start'])
        meta = read_json(path.parent / ('meta_%s.json' % TAG), {})
        roles_path = 'visit_roles_repaired.json' if data.get('repairs') else 'visit_roles.json'
        role_result = read_json(path.parent / roles_path, {}) if clip else {}
        roles = role_result.get('people', {})
        sync = read_json(path.parent / 'sync_estimate.json', {})
        coverage.append({'clip': path.parent.name, 'start': base, 'seconds': meta.get('seconds'),
                         'sync_status': sync.get('status', 'unavailable'),
                         'cam1_to_cam2_s': sync.get('cam1_to_cam2_s'), 'repairs': data.get('repairs', [])})
        for p in data.get('people', []):
            t, xy = np.asarray(p['t'], float) + base, np.asarray(p['xy'], float)
            valid = np.isfinite(t) & np.isfinite(xy).all(axis=1)
            t, xy = t[valid], xy[valid]
            if len(t) < 3:
                continue
            order = np.argsort(t); t, xy = t[order], xy[order]
            sources = [dict(q, t=base + q['t'], raw_t=base + q.get('raw_t', q['t']),
                            clip=path.parent.name) for q in p.get('sources', [])]
            obs = np.asarray(p.get('observations', []),float)
            if obs.size:
                obs = obs[np.isfinite(obs).all(axis=1)]
                obs = obs[np.argsort(obs[:,0])]
                obs[:,0] += base
            out.append({'observations': obs, 'key': '%s:%s' % (path.parent.name, p['id']), 'clip': path.parent.name,
                        't': t, 'xy': xy, 'embedding': np.asarray(p.get('embedding', []), float),
                        'model': p.get('embedding_model'), 'sources': sources, 'height_m': p.get('height_m'),
                        'cams': p.get('cams', []), 'role_model': roles.get(str(p['id']), {}),
                        'staff_threshold': role_result.get('threshold')})
    return out, coverage


def join_windows(nodes, max_gap=120, appearance=0.25, margin=0.05):
    """Only mutual clear seam matches, with geometry and one identity per window.

    Existing thresholds from stitch.py; these visit joins still need owner validation.
    """
    candidates = []
    for i, a in enumerate(nodes):
        for j, b in enumerate(nodes):
            gap = b['t'][0] - a['t'][-1]
            if i == j or a['clip'] == b['clip'] or not -0.2 <= gap <= max_gap:
                continue
            ea, eb = a['embedding'], b['embedding']
            if not len(ea) or ea.shape != eb.shape or not a['model'] or a['model'] != b['model']:
                continue
            dist = np.linalg.norm(a['xy'][-1] - b['xy'][0])
            if dist > 0.5 + 2 * max(0, gap):
                continue
            cosine = 1 - float(ea @ eb / max(np.linalg.norm(ea) * np.linalg.norm(eb), 1e-9))
            cost = cosine + 0.0075 * max(0, gap - 30) / 60 + 0.02 * dist
            if cost <= appearance:
                candidates.append((cost, i, j))
    parent = list(range(len(nodes)))
    clips = {i: {a['clip']} for i, a in enumerate(nodes)}
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    links = []
    for cost, i, j in sorted(candidates):
        rivals = [v for v, a, b in candidates if (a == i or b == j) and (a, b) != (i, j)]
        if rivals and min(rivals) - cost < margin:
            continue
        a, b = find(i), find(j)
        if a == b or clips[a] & clips[b]:
            continue
        parent[b] = a; clips[a] |= clips.pop(b)
        links.append({'a': nodes[i]['key'], 'b': nodes[j]['key'], 'cost': round(cost, 4)})
    groups = {}
    for i in range(len(nodes)):
        groups.setdefault(find(i), []).append(nodes[i])
    return list(groups.values()), links


def door_events(day, root):
    from live_events import key_of
    updates = {}
    rp = root / 'data/live/records' / ('roles_%s.jsonl' % day)
    for p, target in [(rp, updates)]:
        if p.exists():
            for line in p.read_text(encoding='utf-8').splitlines():
                try:
                    r = json.loads(line); target[r['key']] = r
                except (ValueError, KeyError):
                    pass
    answers = read_json(root / 'data/visits' / day / 'people_answers.json', {})
    events = []
    path = root / 'data/live/events_cam1.jsonl'
    for line in path.read_text(encoding='utf-8').splitlines() if path.exists() else []:
        try:
            e = json.loads(line)
            if not e.get('clock', '').replace('-', '').startswith(day) or e.get('engine') != 'doorseg_c+zones':
                continue
            key = key_of(e); owner = answers.get('%.1f' % e['t'])
            if owner == 'x':
                continue
            role = updates.get(key, {}).get('role') or e.get('role')
            if owner is not None:
                role = 'staff' if owner in answers.get('_staff', []) else 'customer'
            events.append(dict(e, key=key, seconds=clock(e['clock']), role=role))
        except (ValueError, KeyError, TypeError):
            continue
    return sorted(events, key=lambda e: e['seconds'])


def appearance_anchors(groups, events, a, ab, scores):
    """Use the live event's own camera-1 crops where both sides are distinctive."""
    candidates = np.full((len(groups), len(events)), -np.inf)
    for i, group in enumerate(groups):
        for node in group:
            if 'cam1' not in node.get('cams', ()) or not node.get('observations', np.empty(0)).size:
                continue
            ident = node['key'].rsplit(':', 1)[-1]
            times = node['observations'][:, 0]
            xy = node['observations'][:, 1:3]
            nearest = a + np.clip((xy-a) @ ab / (ab @ ab), 0, 1)[:, None] * ab
            near_door = np.linalg.norm(xy - nearest, axis=1) <= 1.5
            for j, event in enumerate(events):
                score = scores.get(event['key'], {}).get(ident)
                if score is not None and np.any(near_door & (abs(times - event['seconds']) <= 6)):
                    candidates[i, j] = max(candidates[i, j], score)
    result = {}
    for i, j in zip(*np.where(candidates >= .66)):
        score = candidates[i, j]
        rivals = np.r_[np.delete(candidates[i], j), np.delete(candidates[:, j], i)]
        if len(rivals) and score - max(rivals) < .06:
            continue
        result[i] = (j, float(score))
    return result


def anchor(groups, events, kind, door, scores=None):
    """One event per group endpoint, one group per event, ambiguous cases left open."""
    a, b = np.asarray(door['door_a']), np.asarray(door['door_b'])
    ab = b-a
    selected = [e for e in events if e['kind'] == kind]
    costs = np.full((len(groups), len(selected)), 1e6)
    appearance = appearance_anchors(groups, selected, a, ab, scores) if scores else {}
    used = {j for j, _ in appearance.values()}
    fields = ('key', 'kind', 'clock', 'seconds', 'role', 'photo')
    result = {i: dict({k: selected[j].get(k) for k in fields}, match='appearance', score=score)
              for i, (j, score) in appearance.items()}
    endpoint = 0 if kind == 'in' else -1
    for i, group in enumerate(groups):
        if i in appearance:
            continue
        piece = min(group, key=lambda p: p['t'][0]) if kind == 'in' else max(group, key=lambda p: p['t'][-1])
        t = piece['t'][endpoint]
        # Restrict anchors to a visible endpoint by the physical doorway.
        point = piece['xy'][endpoint]
        projection = np.clip((point-a) @ ab / (ab @ ab), 0, 1)
        distance = float(np.linalg.norm(point-(a+projection*ab)))
        if distance > 1.5:
            continue
        for j, e in enumerate(selected):
            if j in used:
                continue
            delta = abs(e['seconds'] - t)
            if delta <= 6:
                costs[i, j] = delta + distance
    if costs.size:
        rows, cols = linear_sum_assignment(costs)
        for i, j in zip(rows, cols):
            c = costs[i, j]
            rivals = np.r_[np.delete(costs[i], j), np.delete(costs[:, j], i)]
            if c < 1e6 and (not len(rivals) or np.min(rivals) - c >= 1):
                result[i] = {k: selected[j].get(k) for k in fields}
    return result


def trajectory(group):
    times, points = [], []
    for node in sorted(group, key=lambda n: n['t'][0]):
        # Do not fabricate a smooth walk through recording gaps or long occlusions.
        obs = node.get('observations', np.empty((0,4)))
        ot = obs[:,0] if obs.size else node['t']
        oxy = obs[:,1:3] if obs.size else node['xy']
        foot = obs[:,3].astype(bool) if obs.size else np.zeros(len(ot),bool)
        for ids in np.split(np.arange(len(ot)), np.where(np.diff(ot) > 3)[0] + 1):
            if not len(ids):
                continue
            t, xy, speed, _ = visit_traj.smooth(np.round(ot[ids] / 0.2) * 0.2, oxy[ids], foot[ids])
            times.extend(t); points.extend(np.c_[xy, speed].tolist())
    order = np.argsort(times)
    return np.asarray(times)[order], np.asarray(points)[order]


def zone_times(t, points, zones):
    import cv2
    out = []
    for zone in zones:
        polygon = np.asarray(zone['polygon'], np.float32)
        inside = np.array([cv2.pointPolygonTest(polygon, tuple(map(float, xy[:2])), False) >= 0 for xy in points])
        dt = np.r_[np.minimum(np.diff(t), 0.2), 0.0]
        out.append({'name': zone['name'], 'seconds': round(float(dt[inside].sum()), 1)})
    return out


def interior_role(group, door):
    if any(n['role_model'].get('role') == 'staff' for n in group):
        return 'staff'
    if 'inside' not in door:
        return 'unknown'
    a, b, inside = (np.asarray(door[k]) for k in ('door_a', 'door_b', 'inside'))
    tangent = b - a
    normal = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
    normal *= np.sign((inside - a) @ normal)
    for n in group:
        evidence = n['role_model']
        threshold, views = n['staff_threshold'], evidence.get('views', 0)
        if threshold is None or views < 3 or evidence.get('mixed') or 'cam2' not in evidence.get('cameras', []):
            continue
        if evidence['score'] > threshold - .10 or evidence['staff_votes'] > views / 4:
            continue
        # An unanchored indoor track can propose an interaction. Its visit ID
        # stays empty until the door evidence identifies the person uniquely.
        t = n['t'][(n['xy'] - a) @ normal > 1.0]
        if len(t) >= 10 and np.minimum(np.diff(t), .5).sum() >= 10:
            return 'customer'
    return 'unknown'


def build(day, root=ROOT, media=True, clip=None):
    nodes, coverage = load_windows(day, root, clip)
    if not nodes:
        raise ValueError('No completed windows for ' + day)
    groups, links = join_windows(nodes)
    events = door_events(day, root)
    if clip:
        start = coverage[0]['start']
        end = start + (coverage[0]['seconds'] or max(n['t'][-1] - start for n in nodes))
        events = [e for e in events if start <= e['seconds'] < end]
    door = read_json(root / 'data/plan_door.json', None)
    if door is None:
        raise ValueError('Missing floor door calibration')
    repairs = coverage[0]['repairs'] if clip else []
    roles_path = 'visit_roles_repaired.json' if repairs else 'visit_roles.json'
    door_scores = read_json(root / 'data/raw_clips' / clip / roles_path, {}).get('door_scores', {}) if clip else {}
    entries, exits = (anchor(groups, events, kind, door, door_scores) for kind in ('in', 'out'))
    identities = read_json(root / f'data/live/records/identity_{day}.json', [])
    identity_by_key = {e['key']: e for e in identities if e.get('final')} if isinstance(identities, list) else {}
    trajectories, records = {}, []
    zones = read_json(root / 'data/visits/floor_zones.json', [])
    folder = root / 'data/visits' / day; folder.mkdir(parents=True, exist_ok=True)
    if clip:
        folder = folder / 'pilots' / clip
        folder.mkdir(parents=True, exist_ok=True)
    for i, group in enumerate(groups):
        t, pos = trajectory(group)
        roles = {a['role'] for a in (entries.get(i), exits.get(i)) if a and a['role'] in ('customer', 'staff')}
        role = next(iter(roles)) if len(roles) == 1 else 'unknown'
        role_source = 'door' if role != 'unknown' else None
        if clip and not roles:
            role = interior_role(group, door)
            role_source = 'masked_track' if role != 'unknown' else None
        anchors = [identity_by_key.get(a['key'], {}) for a in (entries.get(i), exits.get(i)) if a]
        visit_ids = {e['visit'] for e in anchors if e.get('visit')}
        door_visit_id = next(iter(visit_ids)) if len(visit_ids) == 1 else None
        ident = 'v_' + min(n['key'] for n in group).replace(':', '_')
        trajectories[ident] = (t, pos[:, :2], pos[:, 2])
        record = {'id': ident, 'day': day, 'role': role, 'entry': entries.get(i), 'exit': exits.get(i),
                  'status': 'candidate', 'owner_verified': False, 'role_source': role_source,
                  'door_visit_id': door_visit_id, 'door_identity_conflict': len(visit_ids) > 1,
                  'cameras': sorted({cam for n in group for cam in n['cams']}),
                  'role_evidence': [n['role_model'] for n in group if n['role_model']],
                  'fragments': [n['key'] for n in group], 'height_m': None,
                  'start': float(t[0]), 'end': float(t[-1]),
                  'trajectory': np.c_[t, pos].round(3).tolist(), 'zones': zone_times(t, pos, zones),
                  'zones_status': 'configured' if zones else 'floor zones not configured', 'interactions': []}
        heights = [n['height_m'] for n in group if n['height_m'] is not None]
        if heights:
            record['height_m'] = round(float(np.median(heights)), 2)
        record['coverage_gaps'] = [[round(float(a), 2), round(float(b), 2)] for a, b in zip(t[:-1], t[1:]) if b-a > 3]
        record['door_bounded'] = bool(record['entry'] and record['exit'] and not record['door_identity_conflict']
                                      and record['entry']['seconds'] < record['exit']['seconds'])
        record['media'] = {'status': 'not_requested' if not media else 'role_not_customer'}
        if media and role == 'customer':
            try:
                from visit_media import render
                record['media'] = render(day, ident, [s for n in group for s in n['sources']], folder)
            except Exception as exc:
                record['media'] = {'status': 'failed', 'error': str(exc)[:300]}
        records.append(record)
    staff = {r['id']: trajectories[r['id']] for r in records
             if r['role'] == 'staff' and not r['door_identity_conflict']}
    bridge_support = 2.0 if clip else 0.0
    for record in records:
        if record['role'] == 'customer' and not record['door_identity_conflict']:
            record['interactions'] = visit_traj.interactions(trajectories[record['id']], staff,
                                                            bridge_support_s=bridge_support)
        atomic_json(folder / (record['id'] + '.json'), record)
    manifest = {'day': day, 'coverage': coverage, 'links': links, 'visits': records,
                'quality': {'verified_visits': 0, 'note': 'Candidate joins and interactions need owner labels'},
                'unanchored_events': [e['key'] for e in events if e['key'] not in {a['key'] for a in list(entries.values())+list(exits.values())}]}
    if clip:
        manifest['interaction_policy'] = {'minimum_contact_s': 10.0, 'bridge_support_s': bridge_support}
    atomic_json(folder / 'index.json', manifest)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('day'); parser.add_argument('--no-media', action='store_true')
    parser.add_argument('--clip', help='Build only this replay under the day’s pilots folder')
    args = parser.parse_args()
    if not (len(args.day) == 8 and args.day.isdigit()):
        parser.error('DAY must be YYYYMMDD')
    if args.clip and not (args.clip.isascii() and args.clip.replace('_', '').isalnum()):
        parser.error('Invalid clip name')
    result = build(args.day, media=not args.no_media, clip=args.clip)
    print('%s: %d candidates, %d window joins' % (args.day, len(result['visits']), len(result['links'])))
