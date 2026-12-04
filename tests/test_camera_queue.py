"""04.12: the frame queue of the live door is bounded (03.12: 12 000 frames, ~30 GB, when the door fell behind)."""
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'multicam'))


def test_ticker_drops_old_frames(tmp_path, monkeypatch):
    monkeypatch.setenv('RA_LIVE_OUT', str(tmp_path))
    import importlib
    import camera
    camera = importlib.reload(camera)
    monkeypatch.setattr(camera, 'TICK', 0.002)
    monkeypatch.setattr(camera, 'MAX_QUEUE', 10)
    q = queue.Queue()
    g = camera.Grabber('rtsp://nowhere', q)
    frame = np.zeros((4, 4, 3), np.uint8)

    def feed():
        while not g.stop:
            with g.lock:
                g.latest = (time.time(), frame)
            time.sleep(0.001)
    threading.Thread(target=feed, daemon=True).start()
    threading.Thread(target=g.ticker, daemon=True).start()
    time.sleep(0.5)                                   # nobody reads: ~250 ticks
    g.stop = True
    time.sleep(0.05)
    assert q.qsize() <= 10
    assert g.dropped > 100
    t = [q.get_nowait()[0] for _ in range(q.qsize())]
    assert t == sorted(t) and time.time() - t[-1] < 0.2   # the newest frames are kept
