import json,time,torch,cv2,numpy as np
from dataclasses import replace
from pathlib import Path
import door_seg as S
from door_seg_track import Tracker,Config,centre,shifted_iou
r=S.ROOT/'data/quality_backups/doorseg_tracker_diag';saved=torch.load(r/'train_predictions.pt',weights_only=False)
class ShapeTracker(Tracker):
 def cost(self,tr,p,tick):
  cost=super().cost(tr,p,tick)
  if not np.isfinite(cost) or tick-tr.tick!=1:return cost
  iou=min(shifted_iou(tr.pred[0],p[0],tr.pred[4]),shifted_iou(p[0],tr.pred[0],p[3]))
  return .3*cost+.7*(1-iou)
def mask_box(p):
 y,x=np.nonzero(p[0]);return (p[0],np.array([x.min()*4,y.min()*4,(x.max()+1)*4,(y.max()+1)*4],float),*p[2:]) if len(x) else p
variants=[('b2',Tracker,Config(),False),('strict_cost',Tracker,replace(Config(),max_cost=.65),False),('strict_margin',Tracker,replace(Config(),ambiguity=.15),False),('no_gap',Tracker,replace(Config(),max_gap=1),False),('short_gap',Tracker,replace(Config(),max_gap=6),False),('mask_box',Tracker,Config(),True),('shape',ShapeTracker,Config(),False),('shape_mask_box',ShapeTracker,Config(),True)]
results={}
for name,cls,conf,mb in variants:
 tr=cls(conf);prev={};ownership={};total=continued=wrong_adj=wrong_global=0;raw={};started=time.perf_counter()
 for tick,p,gt,_ in saved:
  linked=tr.update(tick,[mask_box(pp) for pp in p] if mb else p)
  matches=S._match([z[0] for z in p],[m for m,b,w in gt]);now={gt[j][2]:linked[i][0] for i,j,_ in matches}
  for who,pid in now.items():
   if who in prev:total+=1;continued+=int(prev[who]==pid)
   wrong_adj+=int(any(other!=who and pp==pid for other,pp in prev.items()))
   if pid in ownership and ownership[pid]!=who:wrong_global+=1
   ownership.setdefault(pid,who)
  prev=now
 results[name]={'stats':tr.stats,'true_links':total,'continued':continued,'broken':total-continued,'wrong_adj':wrong_adj,'wrong_global':wrong_global,'ms':1000*(time.perf_counter()-started)/len(saved)};print(name,results[name],flush=True)
(r/'sweep.json').write_text(json.dumps(results,indent=2))
