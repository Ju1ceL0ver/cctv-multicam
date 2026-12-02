"""Review video for a raw clip: cam1 | cam2 | floor plan, one colour and number per person.

usage: render_raw.py CLIP FROM_S TO_S [out.mp4] [--web]"""
import argparse
import subprocess
import tempfile
import sys, os, json, cv2, numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT); sys.path.insert(0, ROOT)
from datetime import datetime, timedelta
from person3d import Camera, map_cam1
from fusion2 import build, fuse, REG, DOOR, door_side
from clipdata import load
from rawsource import Stream, FPS
from topview import render
from storage import read_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('clip')
parser.add_argument('start', type=float)
parser.add_argument('end', type=float)
parser.add_argument('out', nargs='?')
parser.add_argument('--web', action='store_true', help='Encode the output as browser-compatible H.264')
args = parser.parse_args()
clip, t0, t1 = args.clip, args.start, args.end
out_path = args.out or os.path.join('data', 'raw_clips', clip, 'review.mp4')
dets, feats, meta, embs = load(clip)
OUT_FPS = 5 if args.web and meta.get('stride', 1) >= 9 else 12.5
raw_dets, _, _, _ = load(clip, apply_sync=False)
association = read_json(os.path.join('data', 'raw_clips', clip, 'people_yolo26x-seg.json'), {}).get('association')
calib = json.load(open('data/calib_final.json'))
cams = {c: Camera(c, calib) for c in ('cam1', 'cam2')}
per_cam, _ = build(cams, dets, feats, embs, meta.get('clean'),
                   pilot_stride=meta.get('stride', 1) if association == 'paired_splits_v1' else None)
segs, people, _ = fuse(per_cam)
items = per_cam['cam1'] + per_cam['cam2']
label = {'cam1': {}, 'cam2': {}}
for pid, p in enumerate(people):
    for si in p['segments']:
        for m in segs[si]['members']:
            it = items[m]
            for di in it['det']:
                label[it['cam']][int(di)] = pid
pilot = read_json(os.path.join('data', 'visits', meta['day'], 'pilots', clip, 'index.json'), {})
plot_people = dict(enumerate(people))
repairs = (pilot.get('coverage') or [{}])[0].get('repairs', [])
if repairs:
    repaired = read_json(os.path.join('data', 'raw_clips', clip, 'people_repaired.json'), {})
    if repaired.get('repairs') != repairs:
        raise ValueError('Review index and repaired identities differ')
    plot_people = {p['id']: dict(p, t=np.asarray(p['t']), xy=np.asarray(p['xy'])) for p in repaired['people']}
    for repair in repairs:
        exceptions = {(pid, t): owner for pid, t, owner in repair.get('exceptions', [])}
        for cam, owners in label.items():
            for di, pid in owners.items():
                at = round(float(dets[cam][di, 0]), 2)
                exception = exceptions.get((pid, at)) if cam == repair['camera'] else None
                if exception is not None:
                    owners[di] = exception
                    continue
                if pid == repair['mixed']:
                    owners[di] = repair['staff'] if at >= repair['at'] else repair['customer']
                elif pid == repair['continuation']:
                    owners[di] = repair['staff'] if at < repair['at'] else repair['customer']
records = {int(v['fragments'][0].rsplit(':', 1)[1]): v for v in pilot.get('visits', [])}
by_id = {v['id']: pid for pid, v in records.items()}
interactions = [(pid, x['staff'], x['start'], x['end'])
                for pid, record in records.items() for x in record['interactions']]
base = [(0, 90, 255), (255, 200, 0), (60, 220, 60), (255, 60, 200), (0, 230, 255), (200, 120, 255), (255, 255, 255),
        (40, 160, 255), (180, 255, 120), (120, 120, 255), (90, 200, 255), (255, 140, 90)]
colors = [base[i % len(base)] for i in range(len(people) + 1)]
ext = (-4.0, 6.5, -6.0, 12.0); res = 0.02
plan2, _, _ = render('cam2', calib, ext)
M = np.array(REG['M'])
plan1, _, _ = render('cam1', calib, ext, A=M[:, :2], T=M[:, 2])
plan = np.where((plan2.sum(2) == 0)[..., None], plan1, plan2)
plan = (plan * 0.5).astype(np.uint8)
to_px = lambda x, y: (int((x - ext[0]) / res), int((ext[3] - y) / res))
plan_points = {pid: ((p['xy'] - [ext[0], ext[3]]) / [res, -res]).astype(np.int32) for pid, p in plot_people.items()}
cv2.line(plan, to_px(*DOOR['door_a']), to_px(*DOOR['door_b']), (0, 220, 255), 8)
cv2.putText(plan, 'door', to_px(*DOOR['door_b']), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 220, 255), 3)
ph = 720; pw = int(plan.shape[1] * ph / plan.shape[0])
streams = {c: Stream(c, meta['day']) for c in ('cam1', 'cam2')}
start = datetime.fromisoformat(meta['start'])
step = int(round(FPS / OUT_FPS))
off = meta.get('cam1_offset_s', 0.0)
offset = {'cam1': off, 'cam2': 0.0}
k0 = int(np.ceil(max(t0, off, 0) * FPS - 1e-8))
k1 = int(np.floor(min(t1, meta['frames'] / FPS + min(off, 0)) * FPS + 1e-8))
if k0 >= k1:
    raise ValueError('No common camera frames in the selected range')
base_seconds = start.hour * 3600 + start.minute * 60 + start.second
for c, s_ in streams.items():
    s_.seek(start + timedelta(seconds=k0 / FPS - offset[c]))
temp = tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(out_path))) if args.web else None
render_path = os.path.join(temp.name, 'preview.mp4') if temp else out_path
vw = cv2.VideoWriter(render_path, cv2.VideoWriter_fourcc(*'mp4v'), OUT_FPS, (640 + pw, 720))
if not vw.isOpened():
    raise RuntimeError('Cannot open review video writer')
k = k0
while k < k1:
    frames = {}
    for c, s_ in streams.items():
        tt, fr = s_.read()
        if fr is None:
            break
        frames[c] = fr
    if len(frames) < 2:
        break
    if (k - k0) % step == 0:
        t_cam2 = k / FPS
        panes = []
        for c in ('cam1', 'cam2'):
            fr = frames[c]
            tt = t_cam2 - offset[c]
            d = raw_dets[c]
            hits = np.flatnonzero(np.abs(d[:, 0] - tt) <= meta.get('stride', 1) / FPS / 2 + 1e-6)
            if len(hits):
                nearest = d[hits[np.argmin(np.abs(d[hits, 0] - tt))], 0]
                hits = hits[d[hits, 0] == nearest]
            for i in hits:
                pid = label[c].get(int(i))
                col = colors[pid] if pid is not None else (110, 110, 110)
                x1, y1, x2, y2 = d[i, 1:5].astype(int)
                cv2.rectangle(fr, (x1, y1), (x2, y2), col, 6 if pid is not None else 2)
                if pid is not None:
                    role = {'staff': ' staff', 'customer': ' customer'}.get(records.get(pid, {}).get('role'), '')
                    cv2.putText(fr, f'{pid}{role}', (x1, max(50, y1 - 12)), cv2.FONT_HERSHEY_SIMPLEX, 2.4, col, 7)
            cv2.putText(fr, c, (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 2.6, (255, 255, 255), 7)
            panes.append(cv2.resize(fr, (640, 360)))
        pl = plan.copy()
        for pid, p in plot_people.items():
            past = np.searchsorted(p['t'], t_cam2 + 1e-6, side='right')
            if past > 1:
                pts = plan_points[pid][max(0, past - 400):past]
                cv2.polylines(pl, [pts], False, colors[pid], 4)
            now = np.nonzero(np.abs(p['t'] - t_cam2) < 0.06)[0]
            if len(now):
                cx, cy = to_px(*p['xy'][now[0]])
                cv2.circle(pl, (cx, cy), 16, colors[pid], -1)
                inside = door_side(p['xy'][now[0]].reshape(1, 2))[0] > 0
                cv2.putText(pl, '%d%s' % (pid, '' if inside else ' (снаружи)'), (cx + 18, cy - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.4, colors[pid], 4)
        pl = cv2.resize(pl, (pw, ph))
        now = start + timedelta(seconds=t_cam2)
        status = 'sync estimated' if meta['sync_status'] == 'accepted' else 'sync unverified'
        cv2.putText(pl, f'{now:%H:%M:%S}  {status}', (12, 36), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
        wall = base_seconds + t_cam2
        active = [f'{pid} + {by_id[staff]}' for pid, staff, a, b in interactions if a <= wall <= b and staff in by_id]
        if active:
            cv2.putText(pl, 'Candidate: ' + ', '.join(active[:3]), (12, 64), cv2.FONT_HERSHEY_SIMPLEX, .7, (80, 220, 255), 2)
        vw.write(np.hstack([np.vstack(panes), pl]))
    k += 1
vw.release()
for stream in streams.values():
    stream.cap.release()
if temp:
    import imageio_ffmpeg
    encoded = os.path.join(temp.name, 'web.mp4')
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-y', '-loglevel', 'error', '-i', render_path,
                    '-c:v', 'libx264', '-preset', 'fast', '-crf', '25', '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart', encoded], check=True)
    os.replace(encoded, out_path)
    temp.cleanup()
print('wrote', out_path, 'people', len(people))
