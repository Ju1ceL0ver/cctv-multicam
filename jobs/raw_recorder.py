"""Record the camera's RTSP stream verbatim, alongside the live pipeline.

Why this exists: the pipeline's own recordings are written from inside its
main loop, so they contain only the frames it managed to process -- measured
at ~12.3 fps against a 25 fps camera, tagged as 25 and therefore also played
back at double speed. Half of the motion information is discarded before the
recorder ever sees it, which is precisely the half a tracker needs.

This process does not decode anything. It remuxes RTSP packets straight to
disk (``-c copy``), so it costs no GPU and almost no CPU, and what lands on
disk is the camera's own 2560x1440 @ 25 fps -- twice the temporal resolution
and twice the linear resolution of anything we have today. Measured on this
camera: 4.1 Mbit/s, 1.8 GB per hour, ~20 GB per trading day.

Verified before writing this: the camera serves two simultaneous clients
without either losing frames (both got 301/301 frames over 12 s), so the live
service is not disturbed.
"""

import os, sys, json, time, shutil, signal, subprocess, threading
from collections import deque
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'multicam'))
import settings  # noqa: E402  (folders and the settings file)

HOME = settings.HOME            # pid/stop/log files of the recorders
ROOT = settings.RETAIL          # runs/raw/<camera>/ lands here
# One process per camera. Each owns runs/raw/<camera>/ and applies its disk cap
# only there, so one camera's recorder can never prune the other's footage (or
# the first two cam1 days, which live directly under runs/raw/<day>).
CAMERA = os.environ.get('RA_RAW_CAMERA', 'cam1')
OUT = os.path.join(ROOT, 'runs', 'raw', CAMERA)
LOG = os.path.join(HOME, '_raw_recorder_%s.log' % CAMERA)
PIDFILE = os.path.join(HOME, '_raw_recorder_%s.pid' % CAMERA)
STOPFILE = os.path.join(HOME, '_raw_recorder_%s.stop' % CAMERA)


def stop_requested():
    return MANAGED_RETENTION and os.path.exists(STOPFILE)

HOURS = (10, 21)              # same trading window as the live service
SEGMENT_SECONDS = 900         # 15-minute files: small enough to copy/inspect
RECORD_DAYS = int(os.environ.get('RA_RAW_DAYS', '5'))
MAX_GIGABYTES = 120.0         # per camera; oldest segments are dropped first
DISK_FREE_FLOOR_GB = 200.0    # never let the volume get tighter than this
MANAGED_RETENTION = os.environ.get('RA_RAW_MANAGED', '1') == '1'
# Keeper owns retention in the multicamera service. Preserve footage awaiting
# annotation; if it cannot free enough space, pause raw capture before the live
# counter runs out of disk. Standalone legacy experiments can opt out explicitly.
MANAGED_FREE_FLOOR_GB = float(os.environ.get('RA_RAW_FREE_GB', '150'))


def acquire_camera_lock():
    """One recorder per camera, including starts from concurrent watchdog tasks."""
    f = open(PIDFILE + '.lock', 'a+b')
    f.seek(0, 2)
    if not f.tell():
        f.write(b'0'); f.flush()
    f.seek(0)
    try:
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def log(*a):
    line = '%s %s' % (time.strftime('%Y-%m-%d %H:%M:%S'), ' '.join(str(x) for x in a))
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def tree_size(path):
    total = 0
    for dp, _, fn in os.walk(path):
        for f in fn:
            try:
                total += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
    return total


def enforce_disk_cap():
    """Drop oldest segments first. Today's own files are fair game here --
    unlike the pipeline's retention, this is scratch data for one experiment,
    and running the volume dry would take the live service down with it."""
    if MANAGED_RETENTION or not os.path.isdir(OUT):
        return
    files = []
    for dp, _, fn in os.walk(OUT):
        for f in fn:
            if f.endswith('.mp4'):
                p = os.path.join(dp, f)
                try:
                    files.append((os.path.getmtime(p), p))
                except OSError:
                    pass
    files.sort()
    limit = MAX_GIGABYTES * 1024 ** 3
    size = sum(os.path.getsize(p) for _, p in files if os.path.exists(p))
    freed = 0
    while files and (size > limit or
                     shutil.disk_usage(OUT).free < DISK_FREE_FLOOR_GB * 1e9):
        _, victim = files.pop(0)
        try:
            s = os.path.getsize(victim)
            os.remove(victim)
            size -= s
            freed += s
        except OSError:
            break
    if freed:
        log('disk cap: freed %.1f GB' % (freed / 1e9))


def capture_has_space():
    return not MANAGED_RETENTION or shutil.disk_usage(OUT).free / 2**30 >= MANAGED_FREE_FLOOR_GB


def within_hours(now=None):
    now = now or datetime.now()
    return HOURS[0] <= now.hour < HOURS[1]


def next_window_start(now=None):
    now = now or datetime.now()
    start = now.replace(hour=HOURS[0], minute=0, second=0, microsecond=0)
    if start <= now:
        start += timedelta(days=1)
    return start


def record_one_day(ff, url, day_end):
    """Run ffmpeg until the window closes, restarting it if the stream drops."""
    day_dir = os.path.join(OUT, datetime.now().strftime('%Y%m%d'))
    os.makedirs(day_dir, exist_ok=True)
    attempt = 0
    disk_paused = False
    while datetime.now() < day_end and not stop_requested():
        if not capture_has_space():
            if not disk_paused:
                log('RAW PAUSED: less than %.0f GiB free; preserving unprocessed footage and live counter' % MANAGED_FREE_FLOOR_GB)
                disk_paused = True
            time.sleep(30)
            continue
        if disk_paused:
            log('raw capture resumed: disk space available')
            disk_paused = False
        remaining = int((day_end - datetime.now()).total_seconds())
        if remaining < 30:
            break
        pattern = os.path.join(day_dir, '%s_%%04d.mp4' % datetime.now().strftime('%H%M%S'))
        cmd = [ff, '-hide_banner', '-loglevel', 'warning',
               '-rtsp_transport', 'tcp', '-i', url,
               '-t', str(remaining), '-c', 'copy', '-an',
               '-f', 'segment', '-segment_time', str(SEGMENT_SECONDS),
               '-reset_timestamps', '1', '-strftime', '0', pattern]
        attempt += 1
        log('ffmpeg start (attempt %d), %d s remaining in window' % (attempt, remaining))
        started = time.time()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        # Drain while ffmpeg runs; a full stderr pipe otherwise freezes capture.
        errors = deque(maxlen=32)
        def drain():
            for line in iter(proc.stderr.readline, b''):
                errors.append(line)
        reader = threading.Thread(target=drain, daemon=True); reader.start()
        last_check = time.time()
        while proc.poll() is None:
            time.sleep(5)
            if stop_requested() or datetime.now() >= day_end or not capture_has_space():
                log('window closed or disk reserve reached; stopping ffmpeg cleanly')
                try:
                    proc.stdin.write(b'q\n'); proc.stdin.flush()
                    proc.wait(timeout=20)    # q closes the MP4 index, unlike TerminateProcess
                except (OSError, subprocess.TimeoutExpired):
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill(); proc.wait()
                break
            if time.time() - last_check > 300:
                last_check = time.time()
                enforce_disk_cap()
                log('recording, %.1f GB on disk' % (tree_size(OUT) / 1e9))
        reader.join(timeout=2)
        err = b''.join(errors)
        proc.stdin.close(); proc.stderr.close()
        ran = time.time() - started
        if stop_requested() or datetime.now() >= day_end:
            break
        log('ffmpeg exited after %.0f s: %s' % (ran, err.decode('utf-8', 'replace')[-300:]))
        # A stream drop should not spin: back off, but stay responsive.
        time.sleep(10)


def main():
    camera_lock = acquire_camera_lock()
    if camera_lock is None:
        log('another recorder for this camera is already running')
        return
    sys.path.insert(0, settings.RA_CODE)
    os.chdir(ROOT)
    import imageio_ffmpeg
    from retail_analytics.config import load_config, load_dotenv, CameraConfig

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    if CAMERA == 'cam1':
        url = load_config().camera.rtsp_url()
    else:
        # .env carries only cam1's credentials; the owner confirmed both cameras
        # share them, so cam2 falls back to cam1's password unless its own is set.
        load_dotenv()
        env = os.environ
        tag = CAMERA.upper()
        url = CameraConfig(
            name=CAMERA,
            ip=env.get('RA_CAM_%s_IP' % tag, '192.168.99.242'),
            user=env.get('RA_CAM_%s_USER' % tag) or env.get('RA_CAM_CAM1_USER', 'admin'),
            password=env.get('RA_CAM_%s_PASSWORD' % tag) or env.get('RA_CAM_CAM1_PASSWORD', ''),
        ).rtsp_url()
    os.makedirs(OUT, exist_ok=True)
    with open(PIDFILE, 'w') as f:
        f.write(str(os.getpid()))
    log('raw recorder %s up (pid %d); window %02d:00-%02d:00, %d day(s), cap %.0f GB'
        % (CAMERA, os.getpid(), HOURS[0], HOURS[1], RECORD_DAYS, MAX_GIGABYTES))
    log('ffmpeg:', ff)
    log('retention:', 'keeper managed; reserve %.0f GiB' % MANAGED_FREE_FLOOR_GB if MANAGED_RETENTION else 'legacy per-camera cap')

    for day in range(RECORD_DAYS):
        if stop_requested():
            break
        if not within_hours():
            start = next_window_start()
            log('waiting until %s' % start.isoformat(timespec='seconds'))
            while datetime.now() < start and not stop_requested():
                time.sleep(30)
        if stop_requested():
            break
        day_end = datetime.now().replace(hour=HOURS[1], minute=0, second=0, microsecond=0)
        log('day %d/%d: recording until %s' % (day + 1, RECORD_DAYS,
                                               day_end.strftime('%H:%M')))
        enforce_disk_cap()
        record_one_day(ff, url, day_end)
        log('day %d done; %.1f GB on disk' % (day + 1, tree_size(OUT) / 1e9))

    log('all requested days recorded; exiting')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        log('FATAL\n' + traceback.format_exc())
    finally:
        try:
            with open(PIDFILE) as f:
                own_pid = f.read().strip() == str(os.getpid())
            if own_pid:
                os.remove(PIDFILE)
        except OSError:
            pass
