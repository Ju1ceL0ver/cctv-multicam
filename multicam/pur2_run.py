import subprocess, sys, os
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
env = dict(os.environ, RA_GATE='0.22')
for a in (['piece_purity.py', 'c103700'], ['run_clip.py', 'c103700']):
    print('>>>', a, flush=True)
    r = subprocess.run([sys.executable] + a, cwd=ROOT, capture_output=True, text=True, env=env)
    print(r.stdout[-3500:], r.stderr[-600:], flush=True)
print('P2 DONE', flush=True)
