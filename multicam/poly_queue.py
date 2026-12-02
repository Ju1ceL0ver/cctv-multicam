import subprocess, sys, os
ROOT = os.path.dirname(os.path.abspath(__file__))
for clip in ('c103700', 'c155236', 'c171400', 'c183400'):
    d = os.path.join(ROOT, 'data', 'raw_clips', clip)
    if not os.path.exists(os.path.join(d, 'dets_yolo26x-seg.npz')):
        print('skip', clip, '(not detected yet)', flush=True); continue
    print('>>>', clip, flush=True)
    subprocess.run([sys.executable, 'polys_pass.py', clip], cwd=ROOT, stdout=sys.stdout, stderr=subprocess.STDOUT)
print('QUEUE DONE', flush=True)
