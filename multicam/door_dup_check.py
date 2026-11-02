"""27.10: duplicates in a door events file (a night re-run of a candidate version) and what it adds over the live version.
dup: the same track repeating its last kind with nothing in between (within 90 s), or the same track+kind within 2 s.
usage: door_dup_check.py DAY CANDIDATE_TAG   (data/door_offline/<day><tag>/ against data/door_offline/<day>/)"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(p):
    out = []
    for line in open(p, encoding='utf-8') if Path(p).exists() else []:
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return sorted(out, key=lambda e: e['t'])


def dups(ev):
    last, bad = {}, []
    for e in ev:
        p = last.get(e['w'])
        if p and p['kind'] == e['kind'] and e['t'] - p['t'] <= 90:
            bad.append((p['clock'][11:], e['clock'][11:], e['kind'], e['w']))
        last[e['w']] = e
    return bad


def main(day, tag):
    base = ROOT / 'data' / 'door_offline'
    new, old = load(base / (day + tag) / 'events_cam1.jsonl'), load(base / day / 'events_cam1.jsonl')
    done_new = set(json.load(open(base / (day + tag) / 'done.json')))
    done_old = set(json.load(open(base / day / 'done.json')))
    common = done_new & done_old
    sys.path.insert(0, str(ROOT))
    from door_offline import files
    wins = [(t0, t0 + d) for f, t0, d in files(day) if f.name in common]
    inside = lambda e: any(a <= e['t'] <= b for a, b in wins)
    new, old = [e for e in new if inside(e)], [e for e in old if inside(e)]
    used, extra = set(), []
    for e in new:
        m = [i for i, f in enumerate(old) if i not in used and f['kind'] == e['kind'] and abs(f['t'] - e['t']) <= 6]
        if m:
            used.add(m[0])
        else:
            pair = any(f['kind'] == e['kind'] and f['w'] != e['w'] and abs(f['t'] - e['t']) <= 2.5 for f in new)
            extra.append((e['clock'][11:], e['kind'], e['w'], 'pair' if pair else 'single'))
    lost = [(f['clock'][11:], f['kind']) for i, f in enumerate(old) if i not in used]
    return dict(files=len(common), new=len(new), old=len(old), dups_new=dups(new), dups_old=dups(old),
                extra_in_new=extra, missing_in_new=lost)


if __name__ == '__main__':
    r = main(sys.argv[1], sys.argv[2])
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in r.items()}))
    for k in ('dups_new', 'extra_in_new', 'missing_in_new'):
        print(k, r[k][:30])
