"""27.10: live door events against the night re-run over the raw recording (door_offline.py), inside the recorded
windows only. An event the re-run finds and live missed means the live loop lost it (frames, lag, restarts); one
both miss is the model or the rules. -> data/door_offline/<day>/compare.json   usage: door_offline_compare.py DAY"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOL = 6.0


def load(p, day):
    out = []
    for line in open(p, encoding='utf-8') if Path(p).exists() else []:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get('engine') == 'doorseg_c+zones' and e['clock'].replace('-', '').startswith(day):
            out.append(e)
    return out


def compare(day):
    sys.path.insert(0, str(ROOT))
    from door_offline import files
    from storage import atomic_json
    wins = [(t0 + 15, t0 + dur - 10) for f, t0, dur in files(day)]        # edges: the tracker warms up
    inside = lambda t: any(a <= t <= b for a, b in wins)
    live = [e for e in load(ROOT / 'data' / 'live' / 'events_cam1.jsonl', day) if inside(e['t'])]
    off = [e for e in load(ROOT / 'data' / 'door_offline' / day / 'events_cam1.jsonl', day) if inside(e['t'])]
    used, both, live_only = set(), [], []
    for e in live:
        m = min(((abs(f['t'] - e['t']), i) for i, f in enumerate(off) if f['kind'] == e['kind'] and i not in used
                 and abs(f['t'] - e['t']) <= TOL), default=None)
        if m:
            used.add(m[1]); both.append((e, off[m[1]]))
        else:
            live_only.append(e)
    off_only = [f for i, f in enumerate(off) if i not in used]
    res = dict(day=day, recorded_h=round(sum(b - a for a, b in wins) / 3600, 2), live=len(live), offline=len(off),
               both=len(both), live_only=[(e['clock'][11:], e['kind']) for e in live_only],
               offline_only=[(e['clock'][11:], e['kind']) for e in off_only])
    atomic_json(ROOT / 'data' / 'door_offline' / day / 'compare.json', res)
    return res


if __name__ == '__main__':
    r = compare(sys.argv[1])
    print({k: (v if not isinstance(v, list) else len(v)) for k, v in r.items()})
