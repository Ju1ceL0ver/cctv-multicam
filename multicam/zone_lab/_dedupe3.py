# offline, read-only: the live loop's de-duplication of events on /doorside train and test
import json
src = open('exp_queue.py').read().split('done = set()')[0]
exec(src)
cfg = dict(SM=0.0, thr=.6, inh_overlap=.3, door_s=2.0, pair_s=3.0, rules_first=1, door_near=1.5, door_px=1, door_foot=['door'], door_foot_tol=5)
rows = rows_for({'max_gap': 15, 'cont': .5})
def live_filter(ev, mode):
    told, out = [], []
    for e in sorted(ev, key=lambda e: e['t']):
        ke = e['t'] * 12.5
        same_track = any(x['kind'] == e['kind'] and str(x['w']) == str(e['w']) and abs(x['k'] - ke) <= 750 for x in told)
        near = [x for x in told if x['kind'] == e['kind'] and abs(x['k'] - ke) <= 25]
        if mode == 'live': drop = same_track or bool(near)
        elif mode.startswith('track'):
            W = float(mode[5:]) * 12.5
            drop = any(x['kind'] == e['kind'] and str(x['w']) == str(e['w']) and abs(x['k'] - ke) <= W for x in told)
        elif mode == 'place': drop = same_track or any('x' in x and 'x' in e and ((x['x'] - e['x']) ** 2 + (x['y'] - e['y']) ** 2) ** .5 < .5 * max(x['h'], e['h']) for x in near)
        else: drop = False
        if not drop: out.append(e)
        told.append(dict(e, k=ke))
    return out
for mode in ('track2', 'track5', 'track10', 'track30', 'track60'):
    res = {}
    for role in ('train', 'test'):
        r_ = s_ = t_ = 0
        for t in TAGS:
            if d['tags'][t]['role'] != role: continue
            ev, _ = Q.events(rows[t], dict(Q.BASE4, **cfg)); ev = live_filter(ev, mode)
            m = R.match(dg(t, ev), dg(t, truth[t]))
            for k in ('in', 'out'): r_ += m[k][0]; s_ += m[k][1]; t_ += m[k][2]
        res[role] = [round(2 * r_ / max(1, s_ + t_), 4), r_, s_, t_]
    print(mode, res, flush=True)
