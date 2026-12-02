from pathlib import Path
import time,psutil,json
r=Path(r'C:\Users\ArykovAA\cctv_ai\multicam');run=r/'runs/doorseg_sequence_full_20261011'
end=time.monotonic()+240
while time.monotonic()<end:
 rows=[json.loads(x) for x in (run/'progress.jsonl').read_text().splitlines() if x.strip()]
 if any(x['event']=='validation_complete' for x in rows):
  p=psutil.Process(122296)
  assert '--worker' in p.cmdline() and 'door_seg_sequence_train.py' in ' '.join(p.cmdline())
  (run/'PAUSE').write_text('reload explicit FP32 losses after completed baseline',encoding='utf-8');print('PAUSE requested after complete baseline',flush=True);break
 time.sleep(.25)
else:raise RuntimeError('baseline did not complete; nothing changed')
