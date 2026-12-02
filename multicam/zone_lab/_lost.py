# offline, read-only: which /doorside train crossings the live config finds and door_foot=['door'] loses (and vice versa)
import json, sys
src = open('exp_queue.py').read().split('done = set()')[0]
exec(src)
base = dict(SM=0.0, thr=.6, inh_overlap=.3, door_s=2.0, pair_s=3.0, rules_first=1, door_near=1.5, door_px=1)
rows = rows_for({'max_gap': 15, 'cont': .5})
out = []
for t in TAGS:
    if d['tags'][t]['role'] != 'train': continue
    tr = dg(t, truth[t])
    A, _ = Q.events(rows[t], dict(Q.BASE4, **base)); A = dg(t, A)
    B, _ = Q.events(rows[t], dict(Q.BASE4, **base, door_foot=['door'])); B = dg(t, B)
    for e in A:
        if not any(abs(e['t'] - f['t']) < .01 and e['kind'] == f['kind'] for f in B):
            hit = any(abs(e['t'] - g['t']) <= 6 and g['kind'] == e['kind'] for g in tr)
            near = [r for r in rows[t].get(e['w'], [])] if isinstance(rows[t], dict) else []
            out.append(dict(tag=t, kind=e['kind'], t=round(e['t'], 2), w=e['w'], real=hit))
json.dump(out, open('lost_out.json', 'w'), indent=1); print(out)
