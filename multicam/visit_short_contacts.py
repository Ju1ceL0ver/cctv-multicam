"""Sample short contacts from a recorded pilot and score visible hand reaches."""
import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
import zipfile

import numpy as np

from storage import atomic_json, read_json
from visit_interaction_review import identity_evidence, replay_clock
from visit_traj import interactions

ROOT = Path(__file__).resolve().parent


def short_candidates(manifest):
    def trajectory(v):
        rows = np.asarray(v['trajectory'], float).reshape(-1, 4)
        return rows[:, 0], rows[:, 1:3], rows[:, 3]

    visits = [v for v in manifest['visits'] if not v.get('door_identity_conflict')]
    staff = {v['id']: trajectory(v) for v in visits if v['role'] == 'staff'}
    return [dict(e, customer=v['id']) for v in visits if v['role'] == 'customer'
            for e in interactions(trajectory(v), staff, min_s=6, bridge_support_s=2)
            if e['near_seconds'] < 10]


def sample(root, day, clip, output):
    import cv2
    from rawsource import Stream
    from visits_build import load_windows

    folder = root / 'data/visits' / day / 'pilots' / clip
    manifest = read_json(folder / 'index.json')
    clock = replay_clock(root, clip, manifest)
    if clock is None:
        raise ValueError('Missing replay clock')
    evidence = identity_evidence(manifest, clock)
    nodes, _ = load_windows(day, root, clip)
    source = {n['key']: [s for s in n['sources'] if s['cam'] == 'cam2'] for n in nodes}
    by_id = {v['id']: sorted((s for f in v['fragments'] for s in source.get(f, ())), key=lambda s: s['raw_t'])
             for v in manifest['visits']}
    midnight = datetime.strptime(day, '%Y%m%d')
    cases = short_candidates(manifest)
    frames = []
    stream = Stream('cam2', day)
    try:
        with zipfile.ZipFile(output, 'w') as packet:
            for index, episode in enumerate(cases):
                tracks = [by_id[k] for k in (episode['customer'], episode['staff'])]
                if not all(tracks):
                    continue
                for j, t in enumerate(np.linspace(episode['start'] + .4, episode['end'] - .4, 5)):
                    time = round(float(t) * 25) / 25
                    views = [min(track, key=lambda s: abs(s['raw_t'] - time)) for track in tracks]
                    if max(abs(s['raw_t'] - time) for s in views) > .45:
                        continue
                    stream.seek(midnight + timedelta(seconds=time))
                    _, frame = stream.read()
                    if frame is None:
                        continue
                    boxes = np.asarray([v['box'] for v in views], float)
                    x, y = np.maximum(np.floor(boxes[:, :2].min(0) - 60).astype(int), 0)
                    right, bottom = np.minimum(np.ceil(boxes[:, 2:].max(0) + 60).astype(int), frame.shape[1::-1])
                    crop = frame[y:bottom, x:right]
                    if not crop.size:
                        continue
                    scale = min(1., 560 / max(crop.shape[:2]))
                    image = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 79])
                    if ok:
                        name = f'{index}_{j}.jpg'
                        packet.writestr(name, encoded.tobytes())
                        frames.append({'file': name, 'case': index,
                                       'boxes': ((boxes - [x, y, x, y]) * scale).round(2).tolist()})
            packet.writestr('manifest.json', json.dumps({'evidence': evidence, 'clip': clip,
                            'cases': cases, 'frames': frames}))
    finally:
        if stream.cap is not None:
            stream.cap.release()


def reach(buyer, staff, height):
    """True/False on usable landmarks; None if occlusion obscures the cue."""
    shoulders = buyer[5:7]
    usable = shoulders[shoulders[:, 2] >= .35, :2]
    if not len(usable) or height <= 0:
        return None
    target = usable.mean(axis=0)
    observed = []
    for shoulder, elbow, wrist in ((5, 7, 9), (6, 8, 10)):
        if min(staff[[shoulder, elbow, wrist], 2]) < .35:
            continue
        arm = staff[wrist, :2] - staff[elbow, :2]
        toward = target - staff[elbow, :2]
        scale = np.linalg.norm(arm) * np.linalg.norm(toward)
        if scale > 0:
            observed.append(np.linalg.norm(staff[wrist, :2] - target) <= .35 * height
                            and arm @ toward >= .65 * scale)
    return bool(any(observed)) if observed else None


def score(packet_path, weights, output):
    import cv2
    from scipy.optimize import linear_sum_assignment
    from imtrack import iou_matrix
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(3)
    with zipfile.ZipFile(packet_path) as packet:
        manifest = json.loads(packet.read('manifest.json'))
        frames = manifest['frames']
        images = [cv2.imdecode(np.frombuffer(packet.read(f['file']), np.uint8), cv2.IMREAD_COLOR) for f in frames]
    votes = [[] for _ in manifest['cases']]
    if images:
        model = YOLO(str(weights))
        for start in range(0, len(images), 12):
            results = model.predict(images[start:start+12], imgsz=512, device='cpu', conf=.18, verbose=False)
            for f, result in zip(frames[start:start+12], results):
                if result.keypoints is None or len(result.keypoints.data) < 2:
                    continue
                boxes = np.asarray(f['boxes'])
                iou = iou_matrix(boxes, result.boxes.xyxy.cpu().numpy())
                a, b = linear_sum_assignment(iou, maximize=True)
                if np.any(iou[a, b] < .30):
                    continue
                buyer, staff = result.keypoints.data.cpu().numpy()[b]
                vote = reach(buyer, staff, boxes[1, 3] - boxes[1, 1])
                if vote is not None:
                    votes[f['case']].append(vote)
    output_rows = [dict(episode, usable=len(row), reach_frames=sum(row), suggested=sum(row) >= 3)
                   for episode, row in zip(manifest['cases'], votes)]
    atomic_json(output, {'clip': manifest['clip'], 'evidence': manifest['evidence'],
                         'model': Path(weights).name, 'episodes': output_rows})
    print(f'{sum(r["suggested"] for r in output_rows)} / {len(output_rows)} short contacts suggested')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)
    collect = commands.add_parser('sample')
    collect.add_argument('day')
    collect.add_argument('clip')
    collect.add_argument('output', type=Path)
    infer = commands.add_parser('score')
    infer.add_argument('packet', type=Path)
    infer.add_argument('weights', type=Path)
    infer.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.stage == 'sample':
        if not re.fullmatch(r'\d{8}', args.day) or not re.fullmatch(rf'cam2_pilot_{args.day}_\d{{4}}_\d{{4}}', args.clip):
            parser.error('Expected YYYYMMDD and matching pilot name')
        sample(ROOT, args.day, args.clip, args.output)
    else:
        score(args.packet, args.weights, args.output)
