import subprocess, sys, os
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
for clip in ('c171400', 'c183400'):
    r = subprocess.run([sys.executable, 'sync_estimate.py', clip], cwd=ROOT, capture_output=True, text=True)
    print(r.stdout.strip()[-300:] or r.stderr[-400:], flush=True)
print('SYNC DONE', flush=True)
