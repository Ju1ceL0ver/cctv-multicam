"""Repair a two-person identity exchange in an offline pilot."""
import sys
from pathlib import Path

import numpy as np

from clipdata import load
from imtrack import iou_matrix
from storage import atomic_json, read_json

ROOT = Path(__file__).resolve().parent


def detection_lookup(dets):
    return {(round(float(row[0]), 2), *np.round(row[1:5], 1).tolist()): i
            for i, row in enumerate(dets)}


def source_index(source, lookup):
    box = np.round(np.asarray(source['box'], np.float32), 1).tolist()
    return lookup.get((round(source['raw_t'], 2), *box))


def piece(person, camera, start, end):
    return [s for s in person['sources'] if s['cam'] == camera and start <= s['t'] < end]


def repair_people(people, roles, dets, embs, clean):
    """Require a known mixed role track and two mutually consistent alternate links."""
    if embs is None or clean is None:
        return people, []
    camera = 'cam2'
    lookup = detection_lookup(dets[camera])
    profiles = roles['people']
    threshold = roles.get('threshold')
    if threshold is None:
        return people, []
    tracks = {p['id']: piece(p, camera, -np.inf, np.inf) for p in people}

    def profile(sources, before, min_views=3):
        rows = [(s, source_index(s, lookup)) for s in sources]
        ids = [i for _, i in rows if i is not None and clean[camera][i]]
        if len(ids) < min_views:
            return None
        vector = np.mean(embs[camera][ids], axis=0)
        norm = np.linalg.norm(vector)
        if norm <= 0:
            return None
        return vector / norm, np.asarray(sources[-1 if before else 0]['box'])

    def compare(left, right, cut):
        a = profile(piece(left, camera, cut - 3, cut), True)
        b = profile(piece(right, camera, cut, cut + 3), False)
        if a is None or b is None:
            return -1., 0., False
        ba, bb = a[1], b[1]
        center = ((ba[:2] + ba[2:]) - (bb[:2] + bb[2:])) / 2
        plausible = np.linalg.norm(center) <= .65 * max(ba[3] - ba[1], bb[3] - bb[1])
        return float(a[0] @ b[0]), float(iou_matrix(ba[None], bb[None])[0, 0]), plausible

    staff = [p for p in people if profiles.get(str(p['id']), {}).get('role') == 'staff' and tracks[p['id']]]
    customers = [p for p in people if tracks[p['id']] and profiles.get(str(p['id']), {}).get('views', 0) >= 3
                 and profiles[str(p['id'])]['score'] <= threshold - .10
                 and not profiles[str(p['id'])].get('mixed')]
    candidates = []
    for mixed in people:
        evidence = profiles.get(str(mixed['id']), {})
        if not evidence.get('mixed') or mixed['cams'] != [camera]:
            continue
        timeline = sorted((t, p) for cam, t, p in evidence.get('timeline', []) if cam == camera)
        if not timeline or timeline[0][1] > threshold - .10 or timeline[-1][1] < threshold + .10:
            continue
        low = max((t for t, p in timeline if p <= threshold - .10), default=np.inf)
        high = min((t for t, p in timeline if p >= threshold + .07), default=-np.inf)
        for left in staff:
            end = tracks[left['id']][-1]['t']
            if not low <= end <= high:
                continue
            for right in customers:
                cut = tracks[right['id']][0]['t']
                if not 0 < cut - end <= 1 or cut > high:
                    continue
                if any(s['cam'] != camera and s['t'] < cut + 3 for s in right['sources']):
                    continue
                a, _, plausible_a = compare(left, mixed, cut)
                b, _, plausible_b = compare(mixed, right, cut)
                stay, _, _ = compare(mixed, mixed, cut)
                cross, _, _ = compare(left, right, cut)
                if plausible_a and plausible_b and min(a, b) >= .80 and min(a - stay, b - cross) >= .04:
                    candidates.append((left, mixed, right, cut, a, b))
    if len(candidates) != 1:
        return people, []
    staff_track, mixed, last, cut, a, b = candidates[0]
    proposal = cut
    staff_model = profile(piece(staff_track, camera, cut - 5, cut - 2), True)
    customer_model = profile(piece(last, camera, cut + 2.5, cut + 5.5), False, min_views=2)
    signs = {}
    if staff_model is not None and customer_model is not None:
        for p in (mixed, last):
            for s in piece(p, camera, cut - 1, cut + 3):
                idx = source_index(s, lookup)
                if idx is None:
                    continue
                v = embs[camera][idx]
                norm = np.linalg.norm(v)
                if norm > 0:
                    signs.setdefault(s['t'], {})[p['id']] = float(v @ (staff_model[0] - customer_model[0]) / norm)
        paired = sorted(t for t, sign in signs.items()
                        if sign.get(mixed['id'], 0) >= .08 and sign.get(last['id'], 0) <= -.08)
        if len(paired) >= 2:
            cut = paired[0]
            before_pair = [t for t, sign in signs.items() if 0 < cut - t <= .5
                           and len(sign) == 1 and sign.get(mixed['id'], 0) >= .15]
            if before_pair:
                cut = min(before_pair)
    lead = tracks[mixed['id']][0]['t']
    previous = []
    for p in customers:
        if p['id'] == last['id'] or not 0 < lead - tracks[p['id']][-1]['t'] <= 1:
            continue
        score, overlap, plausible = compare(p, mixed, lead)
        if plausible and overlap >= .15 and score >= .90:
            previous.append((p, score))
    first = previous[0][0] if len(previous) == 1 else None
    customer_id = (first or last)['id']
    staff_id = staff_track['id']
    exceptions = []
    last_staff_t = tracks[staff_id][-1]['t']
    for t, sign in signs.items():
        # During an occlusion only one person can be visible. Retain a sharp
        # contrary identification when it cannot duplicate the other track.
        if len(sign) != 1 or t <= last_staff_t:
            continue
        ident, margin = next(iter(sign.items()))
        staff_expected = (ident == mixed['id']) == (t >= cut)
        if staff_expected and margin <= -.15:
            exceptions.append([ident, t, customer_id])
        elif not staff_expected and margin >= .15:
            exceptions.append([ident, t, staff_id])
    overrides = {(ident, t): owner for ident, t, owner in exceptions}

    def assigned(p, t):
        ident = p['id']
        gets_staff = (ident == mixed['id']) == (t >= cut)
        return overrides.get((ident, t), staff_id if gets_staff else customer_id)

    def part(p, owner):
        indexes = [i for i, t in enumerate(p['t']) if assigned(p, t) == owner]
        return dict(p, t=[p['t'][i] for i in indexes], xy=[p['xy'][i] for i in indexes],
                    sources=[s for s in p['sources'] if assigned(p, s['t']) == owner],
                    observations=[s for s in p['observations'] if assigned(p, s[0]) == owner])

    def join(base, parts):
        timeline = sorted((t, xy) for p in parts for t, xy in zip(p['t'], p['xy']))
        return dict(base, t=[t for t, _ in timeline], xy=[xy for _, xy in timeline],
                    cams=sorted({s['cam'] for p in parts for s in p['sources']}),
                    sources=sorted((s for p in parts for s in p['sources']), key=lambda s: s['t']),
                    observations=sorted(s for p in parts for s in p['observations']))

    repaired_staff = join(staff_track, [staff_track, part(last, staff_id), part(mixed, staff_id)])
    prefix = [first] if first else []
    repaired_customer = join(first or last, prefix + [part(mixed, customer_id), part(last, customer_id)])
    retired = {p['id'] for p in (staff_track, mixed, last, *prefix)}
    remainder = [p for p in people if p['id'] not in retired]
    repair = {'camera': camera, 'at': cut, 'proposal_at': proposal, 'exceptions': sorted(exceptions),
              'mixed': mixed['id'], 'staff': repaired_staff['id'],
              'customer': repaired_customer['id'], 'continuation': last['id'],
              'similarity': [round(a, 3), round(b, 3)]}
    return sorted(remainder + [repaired_staff, repaired_customer], key=lambda p: p['id']), [repair]


def run(clip):
    folder = ROOT / 'data/raw_clips' / clip
    tracks = read_json(folder / 'people_yolo26x-seg.json', None)
    roles = read_json(folder / 'visit_roles.json', None)
    if tracks is None or roles is None:
        raise ValueError('Requires associated tracks and temporal role evidence')
    dets, _, meta, embs = load(clip, apply_sync=False)
    corrected, repairs = repair_people(tracks['people'], roles, dets, embs, meta.get('clean'))
    atomic_json(folder / 'people_repaired.json', dict(tracks, people=corrected, repairs=repairs))
    print(repairs, flush=True)


if __name__ == '__main__':
    run(sys.argv[1])
