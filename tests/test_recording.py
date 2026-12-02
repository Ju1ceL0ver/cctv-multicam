"""Raw recording while a customer is inside: the state from the door events, and the recorder's clean stop."""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'multicam'))


def test_customer_recording_grace_roles_restarts_and_idle():
    from customer_recording import state
    staff=[dict(t=10,kind='in',role='staff')]
    assert not state(staff,11)['record']
    events=staff+[dict(t=20,kind='in',role='customer')]
    assert state(events,21)['customers']==1
    assert state(events+events,21)['customers']==1
    assert not state(events,2720)['record']
    events.append(dict(t=30,kind='out',role='customer'))
    assert state(events,89)['record']
    assert not state(events,90)['record']
    assert not state([dict(t=30,kind='out',role='customer')],31)['record']
    assert not state([dict(t=20,kind='in',role=None)],21)['record']


def test_managed_recorder_finalizes_mp4_on_stop(monkeypatch,tmp_path):
    import importlib.util, io
    spec=importlib.util.spec_from_file_location('raw_record',Path(__file__).resolve().parents[1]/'jobs/raw_recorder.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    monkeypatch.setattr(mod,'OUT',str(tmp_path));monkeypatch.setattr(mod,'log',lambda *a:None)
    monkeypatch.setattr(mod,'capture_has_space',lambda:True)
    stopped=[False];monkeypatch.setattr(mod,'stop_requested',lambda:stopped[0])
    monkeypatch.setattr(mod.time,'sleep',lambda t:stopped.__setitem__(0,True))
    class Sink(io.BytesIO):
        def close(self): self.saved=self.getvalue();super().close()
    class Process:
        def __init__(self): self.stdin=Sink();self.stderr=io.BytesIO();self.terminated=False
        def poll(self): return None
        def wait(self,timeout): return 0
        def terminate(self): self.terminated=True
    proc=Process()
    monkeypatch.setattr(mod.subprocess,'Popen',lambda *a,**kw:proc)
    from datetime import timedelta
    mod.record_one_day('ffmpeg','rtsp://test',datetime.now()+timedelta(seconds=60))
    assert proc.stdin.saved==b'q\n'
    assert not proc.terminated
