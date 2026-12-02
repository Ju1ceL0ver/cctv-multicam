import subprocess, sys, os
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
CONFIGS = [
    ('A: 1.5s memory, no re-acquire', {'RA_MAXAGE': '1.5', 'RA_REACQ': '0'}),
    ('B: 4s memory + re-acquire',     {'RA_MAXAGE': '4.0', 'RA_REACQ': '1'}),
    ('C: 4s memory, no re-acquire',   {'RA_MAXAGE': '4.0', 'RA_REACQ': '0'}),
    ('D: 8s memory + re-acquire',     {'RA_MAXAGE': '8.0', 'RA_REACQ': '1'}),
]
for tag, env in CONFIGS:
    e = dict(os.environ, RA_GATE='0.22', RA_TAG=tag, **env)
    r = subprocess.run([sys.executable, 'score_config.py', 'c103700'], cwd=ROOT, capture_output=True, text=True, env=e)
    print(r.stdout.strip()[-400:] or r.stderr[-400:], flush=True)
print('CONFIGS DONE', flush=True)
