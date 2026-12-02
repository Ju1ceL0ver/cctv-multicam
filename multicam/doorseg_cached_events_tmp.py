import os
os.environ.update(RA_SIDE_FINAL='1',RA_DOOR_PIECES='0',RA_DOOR_LINE='1')
import json,pickle,time,numpy as np
import door_seg as S,door_combo as C,door_v2 as D
from door_seg_track import Tracker
from door_seg_link_model import LearnedTracker
r=S.ROOT/'data/quality_backups/doorseg_quick';tag='door_20260918_18720';d=pickle.load((r/(tag+'_appearance.pkl')).open('rb'));side=pickle.load((r/(tag+'_side_cache.pkl')).open('rb'));model=pickle.load((r/'link_model.pkl').open('rb'));model.n_jobs=1
variants={'b2':lambda:Tracker(),'learn_07':lambda:LearnedTracker(model,threshold=.7)};maps={n:{} for n in [*variants,'oracle']};tr={n:m() for n,m in variants.items()};last=None;part=0;newkeys={};t0=time.perf_counter()
for tick,pp,gg in d['records']:
 if last is not None and tick-last!=1:part+=1;tr={n:m() for n,m in variants.items()}
 last=tick
 up=lambda z:(np.unpackbits(z[0],count=184*320).reshape(184,320).astype(bool),*z[1:])
 idx=[i for i,z in enumerate(pp) if z[2]>=.4];p=[up(pp[i]) for i in idx]
 for name in variants:
  linked=tr[name].update(tick,p)
  if tick%3==0:
   for i,(pid,z) in enumerate(linked):maps[name][(tag+'part'+str(part),tick,idx[i])]=str(part)+':'+str(pid)
 if tick%3:continue
 g=[up(z) for z in gg]
 for i,j,_ in S._match([z[0] for z in p],[z[0] for z in g]):maps['oracle'][(tag+'part'+str(part),tick,idx[i])]=str(part)+':'+g[j][2]
 for i in idx:newkeys[(tag,tick,i)]=(tag+'part'+str(part),tick,i)
live=C.Live();live.obs={newkeys[k]:v for k,v in side['obs'].items() if k in newkeys};live.raw={newkeys[k]:v for k,v in side['raw'].items() if k in newkeys}
inside=lambda t:any(a*.08+1<=t<(b-1)*.08-1 for a,b in d['parts']);rep={}
for name in maps:
 ev=[e for e in live.events(None,maps[name]) if inside(e['t'])];m=D.match(ev,side['truth'],6.);rep[name]={'counts':{kind:{key:m[kind][key] for key in ('hit','pred','true')} for kind in ('in','out')},'events':[{'kind':e['kind'],'t':e['t'],'w':e['w']} for e in ev]};print(name,rep[name]['counts'],flush=True)
rep['s']=time.perf_counter()-t0;print('seconds',rep['s'],flush=True);(r/'cached_events_report.json').write_text(json.dumps(rep,indent=2))
with (r/(tag+'_side_maps.pkl')).open('wb') as f:pickle.dump({'maps':maps,'obs':live.obs,'raw':live.raw,'truth':side['truth'],'parts':d['parts']},f)
