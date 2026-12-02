import subprocess, sys, os
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
r = subprocess.run([sys.executable, 'run_clip.py', 'c103700'], cwd=ROOT, capture_output=True, text=True, env=dict(os.environ, RA_GATE='0.22'))
print(r.stdout[-4000:], r.stderr[-800:], flush=True)
print('FINAL DONE', flush=True)
