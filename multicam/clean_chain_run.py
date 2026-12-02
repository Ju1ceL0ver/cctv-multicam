import subprocess, sys, os
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
for a in (['calibrate_tracker.py', 'c103700'], ['calibrate_thresholds.py', 'c103700'], ['run_clip.py', 'c103700']):
    print('>>>', a, flush=True)
    r = subprocess.run([sys.executable] + a, cwd=ROOT, capture_output=True, text=True)
    print(r.stdout[-2500:], r.stderr[-800:], flush=True)
print('CLEAN DONE', flush=True)
