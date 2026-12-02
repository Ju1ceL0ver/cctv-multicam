import json, sys, cv2, numpy as np
src = open('exp_queue.py').read().split('done = set()')[0]
exec(src)
import lab2 as L2
rows = rows_for({'max_gap': 15, 'cont': .5})['door_20260917_26903']
for r in sorted([r for r in rows if str(r[R.PIECE]) == '197' and 145 <= r[R.K] / 12.5 <= 146.2], key=lambda r: r[R.K]):
    fx, fy = float(r[R.FX]), float(r[R.FY])
    print(round(r[R.K] / 12.5, 2), 'foot', fx, fy, r[R.FOOT], {n: round(cv2.pointPolygonTest(L2.POLY[n], (fx, fy), True), 1) for n in L2.NAMES})
own = json.load(open(r'C:\Users\ArykovAA\cctv_ai\multicam\data\door_v2\door_lines_owner.json'))
print('owner file keys', list(own)[:6])
print('lab2 door poly', L2.POLY['door'].tolist())
print('owner file', json.dumps(own)[:900])
