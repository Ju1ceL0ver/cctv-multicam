"""Wait for the outlines, then redo appearance with masked crops end to end:
embeddings -> thresholds from ground truth -> association -> score. Everything that
depends on crops is recomputed, nothing is tuned by hand."""
import os, sys, time, subprocess
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
PY = sys.executable
CLIPS = ['c103700', 'c155236']


def sh(*args, timeout=None):
    print('>>>', ' '.join(args), flush=True)
    r = subprocess.run([PY] + list(args), cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    print(r.stdout[-3000:], r.stderr[-1500:], flush=True)
    return r.returncode


for clip in CLIPS:
    p = os.path.join('data', 'raw_clips', clip, 'polys_yolo26x-seg.npz')
    while not os.path.exists(p):
        print('%s waiting for outlines of %s' % (time.strftime('%H:%M:%S'), clip), flush=True)
        time.sleep(120)
    sh('embed_clip.py', clip, 'osnet_ain_x1_0_msmt17.pt')
sh('eval_reid.py', *CLIPS)
sh('calibrate_tracker.py', *CLIPS)
sh('calibrate_thresholds.py', *CLIPS)
for clip in CLIPS:
    sh('export_pieces.py', clip)        # redraw the labelling strips with masks
    sh('run_clip.py', clip)
print('CHAIN DONE', flush=True)
