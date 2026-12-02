import subprocess, sys, os
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
for clip in ('c171400', 'c183400'):
    if not os.path.exists(os.path.join('data', 'raw_clips', clip, 'dets_yolo26x-seg.npz')):
        print('skip', clip, flush=True); continue
    for a in (['embed_clip.py', clip, 'osnet_ain_x1_0_msmt17.pt'], ['sync_estimate.py', clip], ['export_pieces.py', clip]):
        print('>>>', clip, a[0], flush=True)
        r = subprocess.run([sys.executable] + a, cwd=ROOT, capture_output=True, text=True,
                           env=dict(os.environ, RA_MASKED='0'))
        print(r.stdout[-700:], r.stderr[-500:], flush=True)
print('PREP DONE', flush=True)
