import subprocess, sys, os
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
env = dict(os.environ, RA_GATE='0.22')
for a in (['render_raw.py', 'c103700', '0', '70', os.path.join('data', 'raw_clips', 'c103700', 'entry.mp4')],
          ['render_raw.py', 'c103700', '430', '500', os.path.join('data', 'raw_clips', 'c103700', 'exit.mp4')]):
    print('>>>', a, flush=True)
    r = subprocess.run([sys.executable] + a, cwd=ROOT, capture_output=True, text=True, env=env)
    print(r.stdout[-500:], r.stderr[-800:], flush=True)
print('RENDER DONE', flush=True)
