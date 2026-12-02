import subprocess, sys, os, glob, base64
ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
for args in (['gt_sheet_raw.py', 'c103700'], ['run_clip.py', 'c103700']):
    print('>>>', args, flush=True)
    r = subprocess.run([PY] + args, cwd=ROOT, capture_output=True, text=True)
    print(r.stdout[-4000:], r.stderr[-2000:], flush=True)
d = os.path.join(ROOT, 'data', 'raw_clips', 'c103700')
for f in sorted(glob.glob(os.path.join(d, 'sheet_*.jpg'))):
    open(f + '.b64', 'w').write(base64.b64encode(open(f, 'rb').read()).decode())
    print('sheet', os.path.basename(f), os.path.getsize(f), flush=True)
print('ALL DONE', flush=True)
