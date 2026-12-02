import json,pickle,time,numpy as np,cv2,tempfile
from pathlib import Path
import door_seg as S
from door_seg_run import save_chunks
cv2.setNumThreads(2)
r=S.ROOT/'data/quality_backups/doorseg_quick'
d=pickle.load((r/'door_20260918_15375.pkl').open('rb'));obs=[]
for tick,pp,_ in d['records'][:200]:
 for j,p in enumerate(pp):
  if p[2]<.4:continue
  mask=np.unpackbits(p[0],count=184*320).reshape(184,320).astype(bool);obs.append((tick,j,(mask,*p[1:])))
t0=time.perf_counter()
for _,_,p in obs:
 m=cv2.resize(p[0][:180].astype(np.uint8),(1920,1080),interpolation=cv2.INTER_NEAREST);ys,xs=np.nonzero(m)
 if len(xs):np.packbits(m[ys.min():ys.max()+1,xs.min():xs.max()+1].reshape(-1))
old=time.perf_counter()-t0
with tempfile.TemporaryDirectory(dir=r) as tmp:
 t0=time.perf_counter();save_chunks(Path(tmp),obs,1920,1080);new=time.perf_counter()-t0
print('export',{'ticks':200,'people':len(obs),'old_crop_s_no_npz':old,'new_s_including_npz':new},flush=True)
import staff_live_learn as L
live=L.LIVE;days=sorted({p.stem for p in (live/'review').glob('20??????.json')});roles={}
for day in days:
 rows,n=L.samples([day]);roles[day]={'people':n,'views':len(rows),'answered':len(L.answered(day)),'staff_people':len({i for _,i,staff,_,_ in rows if staff})}
print('roles',roles,flush=True)
print('backgroundfiles',len(list(S.BGS.glob('20260918*cam1*'))),len(list(S.BGS.glob('door_202*cam1*'))),flush=True)
(r/'cpu_audit_report.json').write_text(json.dumps({'export':{'ticks':200,'people':len(obs),'old_crop_s_no_npz':old,'new_s_including_npz':new},'roles':roles},indent=2))
