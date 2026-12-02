import subprocess, sys, os
ROOT = os.path.dirname(os.path.abspath(__file__))
for clip in ('c155236', 'c103700'):
    print('>>>', clip, flush=True)
    r = subprocess.run([sys.executable, 'embed_clip.py', clip, 'osnet_x0_25_msmt17.pt', 'osnet_ain_x1_0_msmt17.pt'], cwd=ROOT,
                       stdout=sys.stdout, stderr=subprocess.STDOUT)
print('QUEUE DONE', flush=True)
