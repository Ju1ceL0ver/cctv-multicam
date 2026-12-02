"""15.10 owner: the night pass behind the visits -- the day's raw recording of both cameras (raw_hours, 13:00-17:00)
cut into 10-minute windows, each: yolo26x-seg on both cameras (every 3rd frame) -> OSNet looks -> camera clock offset
-> people on the floor (run_clip.py). Then visits_build.py (when it is there) joins them into visits.
Waits for 21:05, stops before 09:30; a window already done is skipped, so a second night goes on.
usage: night_visits.py [DAY] [FROM-TO] [--pilot]"""
import argparse, os, subprocess, sys, time
from datetime import datetime, timedelta
from pathlib import Path
from storage import atomic_json, read_json
ROOT = Path(__file__).resolve().parent
PY = r'C:\Users\ArykovAA\AppData\Local\miniconda3\envs\cctv_base\python.exe'
ROLE_PY = str(ROOT.parent / 'venv_rfdetr' / 'Scripts' / 'python.exe')
DAY = time.strftime('%Y%m%d')
SPAN = '13:01-17:00'
WIN = 600
OUT = ROOT / 'data' / 'night_visits'
RUN = None


def log(m):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / ('%s.log' % (RUN or DAY)), 'a', encoding='utf-8') as f:
        f.write('%s %s\n' % (time.strftime('%m-%d %H:%M:%S'), m))


def night(now=None):
    now = now or datetime.now()
    # The morning of DAY is before its recording, not the following night.
    recorded = datetime.strptime(DAY + SPAN.split('-')[1], '%Y%m%d%H:%M')
    h = now.strftime('%H:%M')
    return now >= recorded and (h >= '21:05' or h < '09:30')


def coverage(day, start, seconds):
    """Verify both files and frame-clock coverage before loading a GPU model.

    rawsource addresses frames at 25 fps; use that same clock, not container fps.
    Reject holes and truncated/unreadable segments instead of skipping over them.
    """
    import cv2
    import rawsource
    end = start + timedelta(seconds=seconds)
    for cam in ('cam1', 'cam2'):
        cursor = start
        for path, began in sorted(rawsource.segments(cam, day), key=lambda r: r[1]):
            if began >= end or began + timedelta(seconds=rawsource.SEG) <= cursor:
                continue
            cap = cv2.VideoCapture(path)
            try:
                count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                readable = cap.isOpened() and count > 0
            finally:
                cap.release()
            if not readable:
                continue
            until = began + timedelta(seconds=min(rawsource.SEG, count / rawsource.FPS))
            if began > cursor + timedelta(seconds=1 / rawsource.FPS):
                continue
            if until > cursor:
                cursor = until
            if cursor >= end:
                break
        if cursor < end:
            return '%s: no readable continuous video at %s' % (cam, cursor.isoformat())
    return None


def step(name, cmd, env=None):
    t0 = time.time()
    now = datetime.now()
    deadline = now.replace(hour=9, minute=30, second=0, microsecond=0)
    if now >= deadline:
        deadline += timedelta(days=1)
    try:
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding='utf-8', errors='replace',
                           timeout=max(1, (deadline-now).total_seconds()),
                           env=dict(os.environ, PYTHONIOENCODING='utf-8', RA_VISITS_NIGHT='1', **(env or {})))
    except subprocess.TimeoutExpired as exc:
        r = subprocess.CompletedProcess(cmd, 124, str(exc.stdout or ''), 'Morning cutoff: process stopped')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ((RUN or DAY) + '_' + name.replace(' ', '_') + '.log')).write_text(
        (r.stdout or '') + '\nSTDERR\n' + (r.stderr or ''), encoding='utf-8')
    log('%s rc=%d %.0f s %s' % (name, r.returncode, time.time() - t0, (r.stderr or '')[-300:].replace('\n', ' | ') if r.returncode else ''))
    return r


def finish_pilot(clip):
    tracks = ROOT / 'data/raw_clips' / clip
    sampling = 'temporal_bins_v3'
    role = read_json(tracks / 'visit_roles.json', {})
    association = read_json(tracks / 'people_yolo26x-seg.json', {}).get('association')
    if role.get('sampling') != sampling or role.get('association') != association:
        if step('interior_role', [ROLE_PY, 'visit_roles.py', clip]).returncode:
            if not night() or step('interior_role_cpu', [ROLE_PY, 'visit_roles.py', clip, '--device', 'cpu']).returncode:
                return 'interior_role'
    if step('pilot_identity_repair', [PY, 'visit_repair.py', clip]).returncode:
        return 'pilot_identity_repair'
    repairs = read_json(tracks / 'people_repaired.json', {}).get('repairs', [])
    repaired_role = read_json(tracks / 'visit_roles_repaired.json', {})
    if repairs and (repaired_role.get('sampling') != sampling or repaired_role.get('repairs') != repairs
                    or repaired_role.get('association') != association):
        if step('repaired_role', [ROLE_PY, 'visit_roles.py', clip, '--repaired']).returncode:
            if not night() or step('repaired_role_cpu', [ROLE_PY, 'visit_roles.py', clip, '--repaired', '--device', 'cpu']).returncode:
                return 'repaired_role'
    if not night() or step('pilot_visits', [PY, 'visits_build.py', DAY, '--clip', clip, '--no-media']).returncode:
        return 'pilot_visits'
    preview = ROOT / 'data/visits' / DAY / 'pilots' / clip / 'replay.mp4'
    if not night() or step('pilot_replay', [PY, 'render_raw.py', clip, '0', str(WIN), str(preview), '--web']).returncode:
        return 'pilot_replay'
    return None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('day', nargs='?', default=DAY)
    parser.add_argument('span', nargs='?', default=SPAN)
    parser.add_argument('--pilot', action='store_true', help='Process one interval up to 10 minutes without rebuilding the day')
    parser.add_argument('--pilot-stride', type=int, default=3)
    parser.add_argument('--pilot-imgsz', type=int, default=1536)
    args = parser.parse_args()
    DAY, SPAN = args.day, args.span
    try:
        a, b = SPAN.split('-')
        t, end = (datetime.strptime(DAY + v, '%Y%m%d%H:%M') for v in (a, b))
        duration = int((end - t).total_seconds())
        if duration <= 0 or (args.pilot and duration > WIN):
            raise ValueError
    except ValueError:
        parser.error('Expected DAY YYYYMMDD and increasing HH:MM-HH:MM; a pilot is at most 10 minutes')
    if args.pilot:
        if args.pilot_stride < 1 or args.pilot_imgsz < 32 or args.pilot_imgsz % 32:
            parser.error('Pilot stride must be positive and image size a positive multiple of 32')
        RUN = f'cam2_pilot_{DAY}_{t:%H%M}_{end:%H%M}'
        WIN = duration
    while not night():
        time.sleep(30)
    clips = []
    while t + timedelta(seconds=WIN) <= end:
        clips.append((RUN or 'v%s_%s' % (DAY[4:], t.strftime('%H%M')), t.strftime('%H:%M:%S'))); t += timedelta(seconds=WIN)
    log('start %s %s: %d windows' % (DAY, SPAN, len(clips)))
    done, skipped, failed = [], {}, {}
    for clip, hms in clips:
        if not night():
            log('morning: stop'); break
        d = ROOT / 'data' / 'raw_clips' / clip
        previous = d / 'people_yolo26x-seg.json'
        if previous.exists() and (not args.pilot or read_json(previous, {}).get('association') == 'paired_splits_v1'):
            done.append(clip); continue
        missing = coverage(DAY, datetime.strptime(DAY + hms, '%Y%m%d%H:%M:%S'), WIN)
        if missing:
            skipped[clip] = missing
            log('skip ' + clip + ': ' + missing)
            continue
        if not (d / 'dets_yolo26x-seg.npz').exists():
            env = {'RA_STRIDE': '3'}
            cmd = [PY, 'detect_raw.py', clip, DAY, hms, str(WIN)]
            if args.pilot:
                env['RA_HOLD'] = 'inf'
                env['RA_STRIDE'] = str(args.pilot_stride)
                weights = ROOT.parent / 'retail_analytics/models/yolo26x-seg.pt'
                cmd.extend([str(weights), str(args.pilot_imgsz)])
            r = step('detect ' + clip, cmd, env)
            if r.returncode:
                failed[clip] = 'detect'
                continue
        if not list(d.glob('emb_*.npz')):
            r = step('embed ' + clip, [PY, 'embed_clip.py', clip, 'osnet_ain_x1_0_msmt17.pt'])
            if r.returncode:
                failed[clip] = 'embed'
                continue
        s = step('sync ' + clip, [PY, 'sync_estimate.py', clip, '--write', '--accept-consistent'])
        if s.returncode:
            failed[clip] = 'sync'
            continue
        if not night():
            log('morning: stop before association'); break
        (d / 'sync_estimate.log').write_text((s.stdout or '')[-2000:], encoding='utf-8')
        association = [PY, 'run_clip.py', clip] + (['--paired-splits'] if args.pilot else [])
        r = step('people ' + clip, association)
        if r.returncode:
            # One clean CPU retry; retain both attempt logs and fail if it repeats.
            r = step('people_retry ' + clip, association,
                     {'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
        if r.returncode == 0:
            done.append(clip)
        else:
            failed[clip] = 'people'
    pilot_failure = None
    if args.pilot and done:
        pilot_failure = finish_pilot(RUN) if night() else 'morning_cutoff'
    atomic_json(OUT / ('%s.json' % (RUN or DAY)), {
        'day': DAY, 'span': SPAN, 'clips': [c for c, _ in clips], 'done': done,
        'skipped': skipped, 'failed': failed, 'pilot_failure': pilot_failure,
        'at': time.strftime('%Y-%m-%d %H:%M:%S'),
    })
    if done and not args.pilot and (ROOT / 'visits_build.py').exists() and night():
        step('visits', [PY, 'visits_build.py', DAY])
    log('end: %d of %d windows' % (len(done), len(clips)))
    if args.pilot and (not done or pilot_failure):
        sys.exit(1)
