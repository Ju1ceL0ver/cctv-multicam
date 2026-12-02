import os
import faulthandler
faulthandler.enable()
os.environ.update(RA_SIDE_FINAL='1',RA_DOOR_PIECES='0',RA_DOOR_LINE='1',RA_SIDE_THREADS='2')
import json,pickle,time,cv2,numpy as np
from dataclasses import replace
import door_seg as S,door_side as DSD,door_sam as DS,door_combo as C,door_v2 as D
from door_seg_track import Tracker,Config
from door_seg_assoc import ScoreTracker
from door_seg_appearance import AppearanceTracker
from door_seg_link_model import LearnedTracker
cv2.setNumThreads(2)
r=S.ROOT/'data/quality_backups/doorseg_quick';results={}
model=pickle.load((r/'link_model.pkl').open('rb'));model.n_jobs=1
variants=[('b2',lambda:Tracker()),('learn_07',lambda:LearnedTracker(model,threshold=.7))]
for file in sorted(r.glob('door_*_appearance.pkl')):
 data=pickle.load(file.open('rb'))
 if not data['tag'].endswith('18720'):continue
 live=C.Live();records=[];maps={n:{} for n,_ in variants};trackers={n:make() for n,make in variants};maps['oracle']={};last=None;part=0;t0=time.perf_counter()
 cap=cv2.VideoCapture(str(S.ROOT/'data/sam31_door'/data['tag']/'cam1/video.mp4'));next_frame=None
 for tick,pp,gg in data['records']:
  if last is not None and tick-last!=1:trackers={n:make() for n,make in variants};part+=1;cap.set(cv2.CAP_PROP_POS_FRAMES,tick)
  last=tick;ok,frame=cap.read()
  if not ok:raise RuntimeError('decode fail')
  p=[(np.unpackbits(z[0],count=184*320).reshape(184,320).astype(bool),*z[1:]) for z in pp]
  ix={id(z):j for j,z in enumerate(p)}
  for name,make in variants:
   use=[z for z in p if z[2]>=.4] if True else p
   linked=trackers[name].update(tick,use)
   if tick%3==0:
    for pid,z in linked:maps[name][(data['tag'],tick,ix[id(z)])]=pid+part*100000
  if tick%3==0:
   g=[(np.unpackbits(z[0],count=184*320).reshape(184,320).astype(bool),*z[1:]) for z in gg]
   indices=[j for j,z in enumerate(p) if z[2]>=.4]
   matched=S._match([p[j][0] for j in indices],[z[0] for z in g])
   for i,j,_ in matched:maps['oracle'][(data['tag'],tick,indices[i])]=g[j][2]
  if tick%3:continue
  rgb=cv2.resize(frame,(1280,720),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
  used=set().union(*(set(maps[n]) for n,_ in variants))
  for j,z in enumerate(p):
   key=(data['tag'],tick,j)
   if key not in used:continue
   ys,xs=np.nonzero(z[0][:180]);
   if not len(xs):continue
   x0,y0,x1,y1=xs.min()*4,ys.min()*4,(xs.max()+1)*4,(ys.max()+1)*4
   crop=cv2.resize(z[0][ys.min():ys.max()+1,xs.min():xs.max()+1].astype(np.uint8),(int(x1-x0),int(y1-y0)),interpolation=cv2.INTER_NEAREST)
   foot=DS.foot_of(crop);fx,fy=(x0+foot[0],y0+foot[1]) if foot else ((x0+x1)/2,y1)
   live.add(key,tick*.08,rgb,(crop,int(x0),int(y0)),[fx/1280,fy/720])
 state=DSD.migrate(data['tag'],data['state']);truth=DSD.events(state['sides'],state.get('merge'),state.get('noperson',[]))
 inside=lambda t:any(a*.08+1<=t<(b-1)*.08-1 for a,b in data['parts'])
 truth=[{'kind':e['kind'],'t':e['t']} for e in truth if inside(e['t'])]
 live.events(None,maps['b2'])
 with (r/(data['tag']+'_side_cache.pkl')).open('wb') as h:pickle.dump({'obs':live.obs,'raw':live.raw,'truth':truth,'parts':data['parts'],'maps':maps},h)
 print('side cache saved',len(live.obs),flush=True)
 report={}
 for name in [n for n,_ in variants]+['oracle']:
  events=[e for e in live.events(None,maps[name]) if inside(e['t'])];m=D.match(events,truth,6.)
  counts={kind:{key:m[kind][key] for key in ('hit','pred','true')} for kind in ('in','out')}
  report[name]={'counts':counts,'events':[{'kind':e['kind'],'t':e['t']} for e in events]};print(data['tag'],name,counts,flush=True)
 with (r/(data['tag']+'_side_cache.pkl')).open('wb') as h:pickle.dump({'obs':live.obs,'raw':live.raw,'truth':truth,'parts':data['parts']},h)
 pool=getattr(live,'_feat_pool',None)
 if pool:pool.shutdown(wait=True)
 cap.release();results[data['tag']]=report;print('seconds',time.perf_counter()-t0,flush=True)
(r/'train_events_resume_report.json').write_text(json.dumps(results,indent=2))
