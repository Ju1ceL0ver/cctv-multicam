# offline, read-only: /doorside train truth events the live config misses, and its false ones, with the track rows near
import json
src = open('exp_queue.py').read().split('done = set()')[0]
exec(src)
cfg = dict(SM=0.0, thr=.6, inh_overlap=.3, door_s=2.0, pair_s=3.0, rules_first=1, door_near=1.5, door_px=1, door_foot=['door'], door_foot_tol=5)
rows = rows_for({'max_gap': 15, 'cont': .5})
out = []
for t in TAGS:
    if d['tags'][t]['role'] != 'train': continue
    tr = dg(t, truth[t]); ev, _ = Q.events(rows[t], dict(Q.BASE4, **cfg)); ev = dg(t, ev)
    used = set()
    for g in tr:
        m = [i for i, e in enumerate(ev) if e['kind'] == g['kind'] and abs(e['t'] - g['t']) <= 6 and i not in used]
        if m: used.add(m[0]); continue
        near = sorted({str(r[R.PIECE]) for r in rows[t] if abs(r[R.K] / 12.5 - g['t']) <= 2})
        people = max([sum(1 for r in rows[t] if r[R.K] == k) for k in {r[R.K] for r in rows[t] if abs(r[R.K] / 12.5 - g['t']) <= 2}] or [0])
        evn = [(e['kind'], round(e['t'], 1), e['w']) for e in ev if abs(e['t'] - g['t']) <= 15]
        out.append(dict(tag=t, miss=g['kind'], t=round(g['t'], 1), tracks=near, max_people=people, events_near=evn))
    for i, e in enumerate(ev):
        if i not in used: out.append(dict(tag=t, false=e['kind'], t=round(e['t'], 1), w=e['w']))
json.dump(out, open('miss_out.json', 'w'), indent=1)
for x in out: print(x)
