import subprocess, sys, os
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
for a in (['piece_purity.py', 'c103700'], ['run_clip.py', 'c103700']):
    print('>>>', a, flush=True)
    r = subprocess.run([sys.executable] + a, cwd=ROOT, capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-600:], flush=True)
print('PUR DONE', flush=True)
