"""Score masked views of offline tracks with TransReID and CSCI.

Run on the store machine under venv_rfdetr: visit_roles.py CLIP [--device cpu].
"""
import argparse
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from clipdata import load
from rawsource import FPS, Stream
from staff_masked import crop_masked
from storage import atomic_json, read_json

ROOT = Path(__file__).resolve().parent
TAG = 'yolo26x-seg'


def collect(people, dets, clean, polygons, meta):
    lookup = {}
    wanted = {cam: defaultdict(list) for cam in dets}
    for cam, rows in dets.items():
        lookup[cam] = {int(round(float(row[0]) * FPS)): [] for row in rows}
        for index, row in enumerate(rows):
            if clean[cam][index]:
                lookup[cam][int(round(float(row[0]) * FPS))].append(index)
    for person in people:
        best = {}
        for source in person.get('sources', []):
            cam = source['cam']
            frame = int(round(source['raw_t'] * FPS))
            for index in lookup[cam].get(frame, []):
                row = dets[cam][index]
                if not np.allclose(row[1:5], source['box'], rtol=0, atol=.06):
                    continue
                height = row[4] - row[2]
                quality = float(row[5] * height)
                bucket = (cam, frame // int(2 * FPS))
                if bucket not in best or quality > best[bucket][0]:
                    best[bucket] = quality, frame, index
                break
        seen_cameras = {key[0] for key in best}
        for cam in sorted(seen_cameras):
            views = sorted((v for key, v in best.items() if key[0] == cam), key=lambda v: v[1])
            bins = 8 if len(seen_cameras) == 1 else 4
            span = views[-1][1] - views[0][1] + 1
            chosen = {}
            for view in views:
                epoch = (view[1] - views[0][1]) * bins // span
                if epoch not in chosen or view[0] > chosen[epoch][0]:
                    chosen[epoch] = view
            for _, frame, index in chosen.values():
                wanted[cam][frame].append((person['id'], index))

    start = datetime.fromisoformat(meta['start'])
    for cam, by_frame in wanted.items():
        if not by_frame:
            continue
        points, offsets = polygons[cam + '_pts'], polygons[cam + '_off']
        stream = Stream(cam, meta['day'])
        try:
            position = 0
            for frame in sorted(by_frame):
                if stream.cap is None or frame - position > 2 * FPS:
                    stream.seek(start + timedelta(seconds=frame / FPS))
                    position = frame
                while position <= frame:
                    stamp, image = stream.read()
                    if image is None:
                        break
                    position += 1
                if image is None:
                    raise ValueError(f'{cam}: recording stopped before frame {frame}')
                if abs((stamp - start).total_seconds() - frame / FPS) > 0.5 / FPS:
                    raise ValueError(f'{cam}: recording discontinuity at frame {frame}')
                for ident, index in by_frame[frame]:
                    xy = points[offsets[index]:offsets[index + 1]]
                    if len(xy) < 3:
                        continue
                    mask = np.zeros(image.shape[:2], np.uint8)
                    cv2.fillPoly(mask, [np.rint(xy).astype(np.int32)], 1)
                    box = dets[cam][index, 1:5]
                    crop = crop_masked(image, mask.astype(bool), box)
                    if crop is not None:
                        scaled = box * np.tile([1280 / image.shape[1], 720 / image.shape[0]], 2)
                        yield ident, cam, scaled, crop, frame / FPS
        finally:
            if stream.cap is not None:
                stream.cap.release()


def door_views(people, meta):
    from visits_build import clock, door_events
    from door_identity import event_vectors

    day = meta['day']
    start = clock(meta['start'])
    cache = ROOT / 'data/door_identity' / day / 'live_features.npz'
    folder = ROOT / 'data/live/event_views' / day
    events = [dict(e, manifest=folder / e['key'] / 'manifest.json')
              for e in door_events(day, ROOT) if start <= e['seconds'] < start + meta['seconds']]
    targets = {}
    if cache.is_file():
        with np.load(cache) as features:
            targets = event_vectors(events, features)
    tracks = []
    extra_targets = {}
    for e in events:
        key = e['key']
        at = e['seconds'] - start
        near_tracks = []
        for person in people:
            near = [s for s in person.get('sources', []) if s['cam'] == 'cam1' and abs(s['raw_t'] - at) <= 8]
            if near:
                near_tracks.append({'id': (key, person['id']), 'sources': near})
        if not near_tracks:
            continue
        if len(targets.get(key, [])) < 3:
            m = read_json(e['manifest'], {})
            imgs = [cv2.imread(str(e['manifest'].parent / Path(v['path']).name)) for v in m.get('views', [])]
            valid = [img for img in imgs if img is not None]
            if len(valid) < 3:
                continue
            extra_targets[key] = valid
        tracks.extend(near_tracks)
    return tracks, targets, extra_targets


def classify(clip, device, repaired=False):
    from door_identity import similarity
    from staff_model import load_current
    from track_emb import teachers

    folder = ROOT / 'data/raw_clips' / clip
    people = read_json(folder / ('people_repaired.json' if repaired else f'people_{TAG}.json'), None)
    if people is None:
        raise ValueError(f'{clip}: missing associated tracks')
    dets, _, meta, _ = load(clip, TAG, apply_sync=False)
    near_door, event_targets, extra_targets = door_views(people['people'], meta)
    with np.load(folder / f'polys_{TAG}.npz') as polygons:
        views = list(collect(people['people'] + near_door, dets, meta['clean'], polygons, meta))
    by_person = defaultdict(list)
    by_event = defaultdict(list)
    if views:
        if device == 'cpu':
            import torch
            torch.set_num_threads(3)
        clf, embed = load_current(ROOT), teachers(device)
        print(f'Scoring {len(views)} views with TransReID + CSCI', flush=True)
        for key, crops in extra_targets.items():
            cloth, shape = embed(crops)
            event_targets[key] = np.concatenate((cloth, shape), axis=1) / np.sqrt(2)
        for i in range(0, len(views), 12):
            ids, cams, boxes, crops, times = zip(*views[i:i + 12])
            cloth, shape = embed(crops)
            scores = clf.predict_proba(cloth, shape, boxes, cams)[:, 1]
            vectors = np.concatenate((cloth, shape), axis=1) / np.sqrt(2)
            for ident, cam, t, score, vector in zip(ids, cams, times, scores, vectors):
                if isinstance(ident, tuple):
                    by_event[ident].append(vector)
                elif np.isfinite(score):
                    by_person[ident].append((cam, t, float(score)))
        threshold = float(clf.threshold)
    else:
        threshold = None
    roles = {}
    for ident, scores in by_person.items():
        values = np.array([p for _, _, p in scores])
        median = float(np.median(values))
        staff_votes = int(np.sum(values >= threshold))
        mixed = np.sum(values >= threshold + .10) >= 2 and np.sum(values <= threshold - .10) >= 2
        confident_staff = not mixed and len(values) >= 3 and staff_votes / len(values) >= .75 and median >= threshold + .10
        role = 'staff' if confident_staff else 'unknown'
        roles[ident] = {'role': role, 'score': round(median, 3), 'views': len(values),
                        'staff_votes': staff_votes, 'mixed': bool(mixed),
                        'cameras': sorted({cam for cam, _, _ in scores}),
                        'timeline': [[cam, t, round(p, 3)] for cam, t, p in scores]}
    door_scores = {}
    for (event, ident), vectors in by_event.items():
        if len(vectors) >= 3:
            score = similarity(event_targets[event], np.asarray(vectors))
            if np.isfinite(score):
                door_scores.setdefault(event, {})[ident] = round(score, 4)
    result = {'model': 'TransReID + CSCI / current_role.pkl', 'sampling': 'temporal_bins_v3',
              'threshold': threshold, 'people': roles, 'door_scores': door_scores,
              'repairs': people.get('repairs', []), 'association': people.get('association')}
    atomic_json(folder / ('visit_roles_repaired.json' if repaired else 'visit_roles.json'), result)
    print(f'{len(roles)} tracks scored, {sum(r["role"] == "staff" for r in roles.values())} staff candidates', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--repaired', action='store_true')
    args = parser.parse_args()
    classify(args.clip, args.device, args.repaired)
