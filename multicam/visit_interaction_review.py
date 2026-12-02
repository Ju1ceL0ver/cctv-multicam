"""Independent episode labels and scoring for a recorded visit pilot."""
import hashlib
import json
import math

from storage import read_json


def replay_clock(root, pilot, manifest):
    """Wall-clock seconds corresponding to the pilot player's first and last frames."""
    if not pilot or not manifest.get('coverage'):
        return None
    window = manifest['coverage'][0]
    if window.get('clip') != pilot or not window.get('seconds'):
        return None
    folder = root / 'data/raw_clips' / pilot
    meta = read_json(folder / 'meta_yolo26x-seg.json', {})
    local = read_json(folder / 'sync_estimate.json', {})
    table = read_json(root / 'data/cam_sync.json', {})
    sync = local if local.get('status') == 'accepted' else (
        table.get('clips', {}).get(pilot) or table.get(manifest['day']) or {}
    )
    offset = sync.get('cam1_to_cam2_s', 0)
    start = window['start'] + math.ceil(max(0, offset) * 25 - 1e-8) / 25
    duration = min(window['seconds'], meta.get('frames', window['seconds'] * 25) / 25 + min(offset, 0))
    end = window['start'] + math.floor(duration * 25 + 1e-8) / 25
    return {'start': start, 'end': end} if end > start else None


def identity_evidence(manifest, clock):
    """Keep labels valid across detector reruns on the same numbered tracks."""
    tracks = [{k: v.get(k) for k in ('id', 'fragments', 'trajectory')} for v in manifest['visits']]
    source = json.dumps([clock, sorted(tracks, key=lambda v: v['id'])], sort_keys=True).encode()
    return hashlib.sha256(source).hexdigest()


def normalize(body, ids, clock):
    reviewed = body.get('reviewed')
    if not isinstance(reviewed, bool):
        raise ValueError('Invalid review status')

    def interval(value):
        start, end = value.get('start'), value.get('end')
        if any(type(x) not in (int, float) for x in (start, end)):
            raise ValueError('Invalid interval')
        if not clock['start'] <= start < end <= clock['end']:
            raise ValueError('Invalid interval')
        start, end = round(start, 2), round(end, 2)
        if not clock['start'] <= start < end <= clock['end']:
            raise ValueError('Interval outside the replay')
        return {'start': start, 'end': end}

    window = interval(body)
    episodes = body.get('episodes')
    if not isinstance(episodes, list) or len(episodes) > 100:
        raise ValueError('Invalid episodes')
    labels = []
    for episode in episodes:
        if not isinstance(episode, dict):
            raise ValueError('Invalid episode')
        staff = episode.get('staff')
        if staff is not None and (not isinstance(staff, str) or staff not in ids):
            raise ValueError('Unknown participant')
        span = interval(episode)
        if span['start'] < window['start'] or span['end'] > window['end']:
            raise ValueError('Episode outside the reviewed interval')
        labels.append(dict(span, staff=staff))
    last_end = {}
    for label in sorted(labels, key=lambda v: v['start']):
        if label['start'] < last_end.get(label['staff'], -math.inf):
            raise ValueError('Episodes for one pair overlap')
        last_end[label['staff']] = label['end']
    return dict(window, reviewed=reviewed, episodes=sorted(labels, key=lambda v: v['start']))


def compare(manifest, reviews, min_iou=.5):
    """Match only identical participants; maximize valid matches before total IoU."""
    from scipy.optimize import linear_sum_assignment
    import numpy as np

    stats = dict(reviewed_visits=0, truth=0, predicted=0, tp=0)
    errors = []
    rows_by_visit = {}
    for visitor in manifest['visits']:
        review = reviews.get(visitor['id'], {})
        if not review.get('reviewed'):
            continue
        stats['reviewed_visits'] += 1
        start, end = review['start'], review['end']
        labels = review['episodes']
        predictions = [dict(p, start=max(p['start'], start), end=min(p['end'], end))
                       for p in visitor.get('interactions', []) if p['end'] > start and p['start'] < end]
        scores = np.zeros((len(labels), len(predictions)))
        for i, a in enumerate(labels):
            for j, b in enumerate(predictions):
                if a['staff'] is None or a['staff'] != b['staff']:
                    continue
                intersection = min(a['end'], b['end']) - max(a['start'], b['start'])
                union = max(a['end'], b['end']) - min(a['start'], b['start'])
                if intersection > 0 and intersection / union >= min_iou:
                    scores[i, j] = min(scores.shape) + 1 + intersection / union
        matched = [(i, j) for i, j in zip(*linear_sum_assignment(scores, maximize=True)) if scores[i, j]]
        stats['truth'] += len(labels)
        stats['predicted'] += len(predictions)
        stats['tp'] += len(matched)
        rows_by_visit[visitor['id']] = {'truth': len(labels), 'predicted': len(predictions), 'tp': len(matched)}
        for i, j in matched:
            a, b = labels[i], predictions[j]
            # Clipped endpoints carry no information about the error beyond review bounds.
            onset = abs(a['start'] - b['start']) if min(a['start'], b['start']) > start else None
            finish = abs(a['end'] - b['end']) if max(a['end'], b['end']) < end else None
            duration = abs((a['end']-a['start']) - (b['end']-b['start']))
            errors.append((onset, finish, duration))
    stats.update(fp=stats['predicted'] - stats['tp'], fn=stats['truth'] - stats['tp'])
    stats['precision'] = stats['tp'] / stats['predicted'] if stats['predicted'] else None
    stats['recall'] = stats['tp'] / stats['truth'] if stats['truth'] else None
    for j, name in enumerate(('start_mae_s', 'end_mae_s', 'duration_mae_s')):
        known = [r[j] for r in errors if r[j] is not None]
        stats[name] = round(sum(known) / len(known), 2) if known else None
    return dict(stats, by_visit=rows_by_visit)
