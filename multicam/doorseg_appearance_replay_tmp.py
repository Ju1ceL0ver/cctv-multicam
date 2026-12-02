import os
os.environ.update(RA_SIDE_FINAL='1',RA_DOOR_PIECES='0',RA_DOOR_LINE='1')
import json,pickle,time,cv2,numpy as np
from dataclasses import replace
import door_seg as S
from door_seg_track import Tracker,Config
from door_seg_assoc import ScoreTracker
from door_seg_appearance import AppearanceTracker
r=S.ROOT/'data/quality_backups/doorseg_quick';results={}
variants=[('b2',lambda:Tracker()),('app_02',lambda:AppearanceTracker(weight=.2)),('app_04',lambda:AppearanceTracker(weight=.4)),('app_07',lambda:AppearanceTracker(weight=.7))]
for file in sorted(r.glob('door_*_appearance.pkl')):
 data=pickle.load(file.open('rb'));records=[]
 for tick,p,g in data['records']:
  unpack=lambda z:(np.unpackbits(z[0],count=184*320).reshape(184,320).astype(bool),*z[1:])
  records.append((tick,[unpack(z) for z in p],[unpack(z) for z in g]))
 details={}
 for name,make in variants:
  tr=make();prev={};owners={};total=correct=wrong=hit=pred=true=0;t0=time.perf_counter();last=None
  for tick,p,g in records:
   if last is not None and tick-last!=1:tr=make();prev={};owners={}
   last=tick;use=[z for z in p if z[2]>=.4] if True else p
   linked=tr.update(tick,use);active=[z for pid,z in linked]
   mm=S._match([z[0] for z in active],[z[0] for z in g]);now={g[j][2]:linked[i][0] for i,j,_ in mm}
   hit+=len(mm);pred+=len(active);true+=len(g)
   for who,pid in now.items():
    if who in prev:total+=1;correct+=int(prev[who]==pid)
    if pid in owners and owners[pid]!=who:wrong+=1
    owners.setdefault(pid,who)
   prev=now
  details[name]={'hit':hit,'pred':pred,'true':true,'f1':2*hit/max(1,pred+true),'links':correct,'link_total':total,'broken':total-correct,'wrong_links':wrong,'s':time.perf_counter()-t0};print(data['tag'],name,details[name],flush=True)
 results[data['tag']]=details
(r/'appearance_replay_report.json').write_text(json.dumps(results,indent=2))
