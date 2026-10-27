"""27.10 owner: the live door run again over the day's raw camera-1 recording, at night, to find what it missed live.

The same door_live_seg.py with --source <raw file>, RA_SOURCE_T0 = the file's own start (session start from the
name HHMMSS_NNNN + the lengths of the session's earlier parts) and RA_LIVE_OUT = data/door_offline/<day>/, so the
live events file, the CRM and the clips are never touched. Only between 21:05 and 09:00 (the GPU belongs to the
live door by day); stops before the next file if the morning has come.

usage: venv_sam3/python door_offline.py DAY [HHMMSS ...]   (only those sessions; default all)
-> data/door_offline/<day>/events_cam1.jsonl (+ snapshots, clips, event views), done.json, offline.log"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = Path(r'C:\Users\ArykovAA\cctv_ai\retail_analytics\runs\raw\cam1')
PY = r'C:\Users\ArykovAA\cctv_ai\venv_sam3\Scripts\python.exe'


def night():
    now = time.strftime('%H:%M')
    return now >= '21:05' or now < '09:00'      # a 15-min file takes < 10 min: done before the keeper looks at 09:50


def files(day, only=None):
    import cv2
    out, start, acc = [], None, 0.0
    for f in sorted((RAW / day).glob('*.mp4')):
        sess, part = f.stem.split('_')
        if only and sess not in only:
            continue
        v = cv2.VideoCapture(str(f)); n, fps = v.get(7), v.get(5) or 25; v.release()
        if part == '0000' or start != sess:
            start, acc = sess, 0.0
        t0 = datetime.strptime(day + sess, '%Y%m%d%H%M%S').timestamp() + acc
        acc += n / fps if n > 0 else 0
        if n > 0:
            out.append((f, t0, n / fps))
    return out


def main(day, only=None):
    out = ROOT / 'data' / 'door_offline' / (day + os.environ.get('RA_OFFLINE_TAG', ''))
    out.mkdir(parents=True, exist_ok=True)
    done_p = out / 'done.json'
    done = json.load(open(done_p)) if done_p.exists() else []
    logf = open(out / 'offline.log', 'a', encoding='utf-8')
    for f, t0, dur in files(day, only):
        if f.name in done:
            continue
        if not night():
            logf.write('%s morning: stop before %s\n' % (time.strftime('%H:%M:%S'), f.name)); break
        env = {k: v for k, v in os.environ.items() if not k.startswith('RA_')}
        env.update(PYTHONIOENCODING='utf-8', RA_ROLE_DEVICE='cpu', RA_ROLE_THREADS='3', RA_LIVE_OUT=str(out),
                   RA_SOURCE_T0='%.3f' % t0)
        a = time.time()
        script = os.environ.get('RA_DOOR_SCRIPT', 'door_live_seg.py')     # 27.10: a candidate version, never the live file
        r = subprocess.run([PY, '-X', 'faulthandler', str(ROOT / script), '--source', str(f)], cwd=str(ROOT),
                           env=env, stdout=logf, stderr=subprocess.STDOUT)
        logf.write('%s %s t0 %s %.0f s video in %.0f s, exit %d\n' % (time.strftime('%H:%M:%S'), f.name,
                   time.strftime('%H:%M:%S', time.localtime(t0)), dur, time.time() - a, r.returncode)); logf.flush()
        if r.returncode == 0:
            done.append(f.name); json.dump(done, open(done_p, 'w'))


if __name__ == '__main__':
    main(sys.argv[1], set(sys.argv[2:]) or None)
