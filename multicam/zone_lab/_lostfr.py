# offline, read-only: frames of the lost entry with the owner's zones, and its track's foot zones near the flip
import json, sys, cv2, numpy as np
src = open('exp_queue.py').read().split('done = set()')[0]
exec(src)
sys.path.insert(0, ".."); import door_mark as DM
tag, T, W = 'door_20260917_26903', 145.2, '197'
rows = rows_for({'max_gap': 15, 'cont': .5})[tag]
mine = sorted([r for r in rows if str(r[R.PIECE]) == W], key=lambda r: r[R.K])
info = [(round(r[R.K] / 12.5, 2), r[R.FOOT], r[R.VFOOT] if len(r) > R.VFOOT else None, r[R.DOOR], r[R.SHOP], [int(r[R.X1]), int(r[R.Y1]), int(r[R.X2]), int(r[R.Y2])])
        for r in mine if abs(r[R.K] / 12.5 - T) <= 3]
json.dump(info, open('lost_rows.json', 'w'))
Z = json.load(open(r'C:\Users\ArykovAA\cctv_ai\multicam\data\door_v2\door_lines_owner.json'))
cols = [(255, 200, 0), (0, 200, 0), (0, 0, 255), (200, 0, 200)]
v = cv2.VideoCapture(str(DM.video(tag))); fps = v.get(5) or 12.5
ims = []
for dt in (-1.5, -0.75, 0, 0.75, 1.5):
    v.set(cv2.CAP_PROP_POS_MSEC, (T + dt) * 1000); ok, im = v.read()
    if not ok: continue
    for z, c in zip(d['zones'], cols):
        cv2.polylines(im, [np.array(z['pts'], np.int32)], True, c, 2)
    for r in mine:
        if abs(r[R.K] / 12.5 - (T + dt)) < .1:
            cv2.rectangle(im, (int(r[R.X1]), int(r[R.Y1])), (int(r[R.X2]), int(r[R.Y2])), (0, 255, 255), 2)
            cv2.circle(im, (int(r[R.FX]), int(r[R.FY])), 7, (0, 255, 255), -1)
    cv2.putText(im, '%+.2f s' % dt, (20, 50), 0, 1.4, (255, 255, 255), 3)
    ims.append(cv2.resize(im, (640, 360)))
g = ims + [np.zeros_like(ims[0])] * (-len(ims) % 3)
cv2.imwrite(r'C:\Users\ArykovAA\cctv_ai\multicam\data\door_identity\_lost.jpg', np.vstack([np.hstack(g[i:i + 3]) for i in range(0, len(g), 3)]))
print('rows', info)
