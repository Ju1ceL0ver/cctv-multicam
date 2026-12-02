import subprocess, sys, os, json, time
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
env = dict(os.environ, RA_GATE='0.22')
# 1) per-clip camera sync for every clip we have (offset drifts through the day)
for clip in ('c103700', 'c155236', 'c171400', 'c183400'):
    r = subprocess.run([sys.executable, 'sync_estimate.py', clip], cwd=ROOT, capture_output=True, text=True, env=env)
    print(r.stdout.strip()[-260:] or r.stderr[-300:], flush=True)
# 2) full pipeline with the most accurate models (yolo26x-seg + OSNet-AIN x1.0)
for clip in ('c103700', 'c171400', 'c183400'):
    r = subprocess.run([sys.executable, 'run_clip.py', clip], cwd=ROOT, capture_output=True, text=True, env=env)
    out = [l for l in r.stdout.splitlines() if 'people' in l or 'one-id' in l or 'identity errors' in l or clip in l]
    print(clip, ' | '.join(out[:4])[:600] or r.stderr[-300:], flush=True)
# 3) refresh the labelling strips so the new clips show masked crops
for clip in ('c171400', 'c183400'):
    subprocess.run([sys.executable, 'export_pieces.py', clip], cwd=ROOT, capture_output=True, text=True, env=env)
print('BEST DONE', flush=True)
