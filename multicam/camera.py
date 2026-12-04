"""Camera 1 for the live door: its RTSP address (retail_analytics config + the settings file) and a reader thread
that hands over the newest frame every tick (0.08 s) or, for a test, every second frame of a recorded file.
Taken unchanged from door_live.py (branch research). Log: data/live/live_cam1.log."""
import os
import queue
import sys
import threading
import time
from pathlib import Path

import settings

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', 'rtsp_transport;tcp')   # UDP loses packets and shreds tracks
LIVE = Path(os.environ.get('RA_LIVE_OUT') or ROOT / 'data' / 'live')   # 09.10: tests on records write elsewhere

TICK = 0.08

MAX_QUEUE = int(os.environ.get('CCTV_MAX_QUEUE') or 50)   # frames waiting for the door, ~4 s at 12.5/s
STALE_S = 2.0                    # 09.10: the stream's newest frame older than this -- no ticks until it comes back

def _safe_print(line):
    """Windows consoles of background jobs cannot print every character (a '>=' sign killed two runs on 06.10)."""
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, 'encoding', None) or 'ascii'
        print(line.encode(enc, 'replace').decode(enc, 'replace'), flush=True)

def log(text):
    line = '%s %s' % (time.strftime('%m-%d %H:%M:%S'), text)
    with open(LIVE / 'live_cam1.log', 'a', encoding='utf-8') as f:
        f.write(line + '\n')
    _safe_print(line)

def camera_url():
    ra = Path(settings.RETAIL)
    sys.path.insert(0, str(ra))
    from retail_analytics.config import load_config, load_dotenv
    try:
        load_dotenv()
    except Exception:
        pass
    return load_config().camera.rtsp_url()

class Grabber(threading.Thread):
    """Reads the stream as fast as it comes; at every tick hands over the newest frame (or a file, for a test, at its
    own pace)."""

    def __init__(self, source, out, ring=None):
        super().__init__(daemon=True)
        self.source, self.out, self.ring = source, out, ring
        self.latest, self.lock, self.stop = None, threading.Lock(), False
        self.dropped, self.drop_logged = 0, 0.0

    def run(self):
        import cv2
        file_mode = not str(self.source).startswith('rtsp')
        pace = os.environ.get('RA_LIVE_PACE') == '1'   # 09.10: a record at the camera's own pace (tests of the lag logic)
        self.w0 = self.tf0 = None
        while not self.stop:
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                log('camera: cannot open, retrying in 5 s')
                time.sleep(5)
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            k = 0
            while not self.stop:
                ok, f = cap.read()
                if not ok:
                    break
                if file_mode:                        # a recorded file: every second frame of 25 is a tick
                    t0 = os.environ.get('RA_SOURCE_T0')           # 07.10: a test on a record -- the record's own clock
                    tf = float(t0) + k / fps if t0 else time.time()
                    if self.ring is not None:
                        self.ring.offer(tf, f)
                    if k % max(1, int(round(fps * TICK))) == 0:
                        if pace:
                            if self.w0 is None:
                                self.w0, self.tf0 = time.time(), tf
                            time.sleep(max(0.0, self.w0 + (tf - self.tf0) - time.time()))
                        self.out.put((tf, f))
                        while self.out.qsize() > 600 and not pace:
                            time.sleep(0.05)
                    k += 1
                else:
                    now = time.time()
                    with self.lock:
                        self.latest = (now, f)
                    if self.ring is not None:
                        self.ring.offer(now, f)
            cap.release()
            if file_mode:
                self.out.put(None)
                return
            log('camera: stream ended, reopening')

    def ticker(self):
        """Live: one frame per tick from the newest one. 09.10: while the stream is silent (the newest frame older than
        STALE_S) nothing is handed over -- not the same frozen frame again and again for SAM to work on."""
        t_next = time.time()
        stale = False
        while not self.stop:
            t_next += TICK
            time.sleep(max(0.0, t_next - time.time()))
            if time.time() - t_next > 5 * TICK:          # fell behind (the machine was busy): catch up, no burst
                t_next = time.time()
            with self.lock:
                f = self.latest
            now_stale = f is None or time.time() - f[0] > STALE_S
            if now_stale != stale:
                stale = now_stale
                log('camera: %s' % ('no new frames, ticks paused' if stale else 'frames again'))
            if not stale:
                # 04.12: the queue is bounded. On 03.12 the door fell behind in the evening (the GPU was busy) and the
                # unbounded queue grew to 12 000 frames, ~30 GB. Past MAX_QUEUE the oldest frames are dropped: the door
                # sees a short gap (the tracker bridges it) instead of falling further and further behind.
                dropped = 0
                while self.out.qsize() >= MAX_QUEUE:
                    try:
                        self.out.get_nowait()
                        dropped += 1
                    except queue.Empty:
                        break
                if dropped:
                    self.dropped += dropped
                    if time.time() - self.drop_logged > 60:
                        self.drop_logged = time.time()
                        log('camera: behind, %d old frames dropped so far' % self.dropped)
                self.out.put((t_next, f[1]))
