"""The RTSP reader thread must survive being sent a truly broken stream.

Root cause fixed here: a 2h41m production run stopped cleanly and silently
after `cv2.VideoCapture.read()` raised `cv2.error` instead of returning
`(False, None)`. The reader thread had no try/except around that call, so the
exception killed the daemon thread; the main loop then timed out waiting for a
frame and logged "source exhausted" -- indistinguishable from a video file
simply ending. These tests pin the fix: an exception from read() must be
treated exactly like a lost connection (reconnect), and if the thread ever
dies anyway, that must be visible rather than silent.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from retail_analytics.pipeline.source import RtspSource


class FakeCapture:
    """A cv2.VideoCapture stand-in whose behaviour the test controls."""

    def __init__(self, script, release_raises: bool = False):
        self.script = list(script)     # each item: (ok, frame) tuple, or a callable raising
        self.release_raises = release_raises

    def read(self):
        if not self.script:
            return True, np.zeros((4, 4, 3), np.uint8)     # idle after the script ends
        action = self.script.pop(0)
        return action() if callable(action) else action

    def get(self, prop):
        return 25.0

    def set(self, *args):
        return True

    def release(self):
        if self.release_raises:
            raise RuntimeError("release failed")


def frame():
    return (True, np.zeros((4, 4, 3), np.uint8))


def gone():
    return (False, None)


def raises(exc=RuntimeError("boom")):
    def _raise():
        raise exc
    return _raise


@contextmanager
def built_source(after_init_script, reconnect_delay: float = 0.02, release_raises=False):
    """A live RtspSource with cv2.VideoCapture faked for its *entire* life.

    The reader thread reconnects on its own schedule, asynchronously, so the
    fake must stay installed for as long as the source exists -- not just
    during construction. An earlier version of this test scoped the patch to
    construction only; every reconnect after that hit the REAL cv2.VideoCapture
    against a nonexistent host and reconnected forever, which looked identical
    to a genuine bug but was purely a test artifact.

    The first capture answers with one successful frame (matching what a real
    camera does for RtspSource.__init__'s synchronous probe) followed by
    `after_init_script`, played out by the reader thread. Every reconnect after
    that opens a fresh, healthy, idling capture.
    """
    opened = {"count": 0}

    def fake_video_capture(url, backend):
        opened["count"] += 1
        if opened["count"] == 1:
            return FakeCapture([frame(), *after_init_script], release_raises=release_raises)
        return FakeCapture([])

    with patch("cv2.VideoCapture", side_effect=fake_video_capture):
        source = RtspSource("rtsp://fake", reconnect_delay=reconnect_delay)
        try:
            yield source
        finally:
            source.release()


def drain_initial_frame(source):
    """Consume the frame read synchronously in __init__, before the reader
    thread has run even one iteration -- otherwise the first read() call in a
    test returns that frame immediately, without exercising the script."""
    assert source.read(timeout=1.0)[0]


def drain_until_frame(source, overall_timeout=3.0):
    deadline = time.monotonic() + overall_timeout
    while time.monotonic() < deadline:
        ok, image = source.read(timeout=0.3)
        if ok and image is not None:
            return True
    return False


def test_an_exception_from_read_reconnects_instead_of_killing_the_thread():
    """The exact failure observed in production."""
    with built_source([raises(RuntimeError("cv2 c++ exception")), frame()]) as source:
        drain_initial_frame(source)
        assert drain_until_frame(source), \
            "a frame must arrive after the read() exception is recovered from"
        assert source.reconnects >= 1
        assert source._thread.is_alive(), "the reader thread must still be running"
        assert source._dead is False


def test_an_ordinary_disconnect_still_reconnects():
    with built_source([gone(), gone()]) as source:
        drain_initial_frame(source)
        assert drain_until_frame(source)
        assert source.reconnects >= 1


def test_a_failing_release_does_not_stop_the_reconnect_loop():
    """release() can itself throw (a locked device, a driver hiccup);
    that must not prevent the reconnect that follows it."""
    with built_source([gone()], release_raises=True) as source:
        drain_initial_frame(source)
        assert drain_until_frame(source)
        assert source.reconnects >= 1


def test_a_dead_reader_is_reported_quickly_once_its_buffer_is_drained():
    with built_source([]) as source:
        drain_initial_frame(source)
        source._stop.set()                       # freeze frame production
        source._thread.join(timeout=2.0)
        assert not source._thread.is_alive()
        source.read(timeout=0.5)                 # drain whatever was left, if anything
        source._dead = True                       # what _guarded_run's finally would set

        started = time.monotonic()
        ok, image = source.read(timeout=5.0)
        elapsed = time.monotonic() - started
        assert ok is False and image is None
        assert elapsed < 1.0, "a dead reader must be reported quickly, not after the full timeout"


def test_a_healthy_reader_is_not_marked_dead():
    with built_source([frame(), frame()]) as source:
        drain_initial_frame(source)
        assert drain_until_frame(source)
        assert source._dead is False


def test_release_closes_the_thread_cleanly():
    with built_source([]) as source:
        drain_initial_frame(source)
        assert drain_until_frame(source, overall_timeout=1.0)
    assert not source._thread.is_alive()
