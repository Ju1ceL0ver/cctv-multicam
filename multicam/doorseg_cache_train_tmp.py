"""One bounded train-only inference pass, cached for fast association experiments."""
import os
os.environ.update(RA_DS_GLUED='1',RA_SIDE_FINAL='1',RA_DOOR_PIECES='0',RA_DOOR_LINE='1')
import time,json,datetime,pickle
from pathlib import Path
import cv2,numpy as np,torch
import door_seg as S,door_seg_fast as F
from door_seg_run import contexts
cv2.setNumThreads(2);torch.set_num_threads(2)
root=S.ROOT/'data/quality_backups/doorseg_quick';root.mkdir(parents=True,exist_ok=True)
state=json.loads((S.ROOT/'data/door_side/20260918.json').read_text())
net=S.DoorSeg('cuda');net.load(torch.load(S.ROOT/'runs/doorseg_b/step8604.pt',map_location='cpu',weights_only=False)['model']);net.yolo.eval();net.off.eval();net.yolo.fuse(verbose=False)
report={}
for tag,st in state.items():
 if not st.get('done') or st.get('role')!='train':continue
 if (root/(tag+'.pkl')).exists():print('cached',tag,flush=True);continue
 src=S.Source(S.ROOT/'data/sam31_door'/tag/'cam1');bg=S.background('20260918','cam1');parts=[(0,min(src.n,625))]
 if src.n>1000:parts.extend([(3500,4100),(6500,min(src.n,7100))])
 records=[];t0=time.perf_counter();counts={'hit':0,'pred':0,'true':0};ious=[]
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  for start,end in parts:
   if start>=src.n:continue
   import bg as B
   if B.running('door_live.py') or datetime.datetime.now().time()>=datetime.time(9,35):print('yield',flush=True);raise SystemExit()
   cap=cv2.VideoCapture(str(src.d/'video.mp4'));cap.set(cv2.CAP_PROP_POS_FRAMES,start)
   asm=F.GPUChannels(bg);prev=np.zeros((S.H,S.W),np.uint8)
   for local,frames in contexts(cap,transform=lambda f:cv2.resize(f,(S.W,S.H),interpolation=cv2.INTER_AREA)):
    tick=start+local
    if tick>=end:break
    p=F.predict(net,asm(frames,prev),thr=.1)
    high=[z for z in p if z[2]>=.4];prev=F.previous_union(high)
    gt=src.people(None,tick);truth=[]
    for who,(m,box) in gt.items():
     mm=np.zeros((184,320),bool);mm[:180]=cv2.resize(m,(320,180),interpolation=cv2.INTER_NEAREST)>0;truth.append((mm,box,who))
    matches=S._match([z[0] for z in high],[z[0] for z in truth]);counts['hit']+=len(matches);counts['pred']+=len(high);counts['true']+=len(truth);ious.extend(z[2] for z in matches)
    # Cache probabilities, geometry, and packed masks; GT owner identity only.
    pack=lambda z:(np.packbits(z[0]),*z[1:])
    records.append((tick,[pack(z) for z in p],[pack(z) for z in truth]))
    if local%200==0:print(tag,tick,len(p),len(truth),flush=True)
   cap.release()
 src.close()
 with (root/(tag+'.pkl')).open('wb') as f:pickle.dump({'tag':tag,'state':st,'parts':parts,'records':records},f,protocol=5)
 report[tag]={'ticks':len(records),'s':time.perf_counter()-t0,'counts':counts,'mask_iou':float(np.mean(ious)) if ious else None};print('DONE',tag,report[tag],flush=True)
(root/'train_cache_report.json').write_text(json.dumps(report,indent=2))
