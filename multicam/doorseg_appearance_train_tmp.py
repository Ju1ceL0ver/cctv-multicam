import pickle,cv2,numpy as np
import door_seg as S
from door_seg_appearance import descriptors
r=S.ROOT/'data/quality_backups/doorseg_quick'
for f in sorted(r.glob('door_*.pkl')):
 d=pickle.load(f.open('rb'));out=r/(f.stem+'_appearance.pkl')
 if out.exists() or f.stem.endswith('_appearance'):continue
 cap=cv2.VideoCapture(str(S.ROOT/'data/sam31_door'/d['tag']/'cam1/video.mp4'));last=None;rows=[]
 for tick,p,g in d['records']:
  if last is None or tick-last!=1:cap.set(cv2.CAP_PROP_POS_FRAMES,tick)
  last=tick;ok,frame=cap.read()
  if not ok:raise RuntimeError('decode')
  pp=[(np.unpackbits(z[0],count=184*320).reshape(184,320).astype(bool),*z[1:]) for z in p]
  vectors=descriptors(frame,pp)
  rows.append((tick,[(*z,v[5]) for z,v in zip(p,vectors)],g))
 cap.release();d['records']=rows
 with out.open('wb') as h:pickle.dump(d,h,protocol=5)
 print('DONE',f.stem,len(rows),flush=True)
