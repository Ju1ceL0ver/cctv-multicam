import os,json,time,copy,datetime
os.environ['RA_DS_GLUED']='1'
import cv2,numpy as np,torch
import door_seg as S,door_seg_fast as F
r=S.ROOT/'data/quality_backups/doorseg_quick';r.mkdir(parents=True,exist_ok=True)
cv2.setNumThreads(2);torch.set_num_threads(2)
src=S.Source(S.ROOT/'data/sam31_door/door_20260918_18720/cam1');rng=np.random.default_rng(1)
xs=[S.sample(src,rng,train=False,at=(None,k))['img'] for k in (40,100,200,300)]
net=S.DoorSeg('cuda');net.load(torch.load(S.ROOT/'runs/doorseg_b/step8604.pt',map_location='cpu',weights_only=False)['model']);net.yolo.eval();net.off.eval();results={}
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
 old=[];fast=[]
 for x in xs:
  img=torch.from_numpy(x)[None].cuda().float()/255;old.append(S.predict(net,img));fast.append(F.predict(net,img))
 eq=[]
 for a,b in zip(old,fast):
  eq.append(dict(counts=[len(a),len(b)],masks_equal=len(a)==len(b) and all(np.array_equal(aa[0],bb[0]) for aa,bb in zip(a,b)),max_offset_error=max([float(np.max(abs(np.r_[aa[3],aa[4]]-np.r_[bb[3],bb[4]]))) for aa,bb in zip(a,b)] or [0])))
 results['equivalence']=eq
 for mode in ('original','vectorized','channels_last','fused'):
  if mode=='channels_last':net.yolo.to(memory_format=torch.channels_last);net.off.to(memory_format=torch.channels_last)
  if mode=='fused':net.yolo.fuse(verbose=False)
  fn=S.predict if mode=='original' else F.predict
  times=[];pd=[]
  for k in range(16):
   img=torch.from_numpy(xs[k%4])[None].cuda().float()/255
   if mode in ('channels_last','fused'):img=img.contiguous(memory_format=torch.channels_last)
   torch.cuda.synchronize();t=time.perf_counter();p=fn(net,img);torch.cuda.synchronize()
   if k>=4:times.append((time.perf_counter()-t)*1000)
   if k<4:pd.append(p)
  agreement=[]
  for a,b in zip(old,pd):
   pairs=S._match([z[0] for z in a],[z[0] for z in b],.5);agreement.append([len(a),len(b),float(np.mean([v[2] for v in pairs])) if pairs else None])
  results[mode]={'median_ms':float(np.median(times)),'p90_ms':float(np.quantile(times,.9)),'agreement':agreement};print(mode,results[mode],flush=True)
# CPU channel cache and prev union exactness
fr=src.frames(200);bg=S.background('20260918','cam1');prev=np.zeros((S.H,S.W),np.uint8);cache=F.Channels(bg)
tt=[]
for fn in (lambda:S.channels(fr,bg,prev),lambda:cache(fr,prev)):
 t=time.perf_counter()
 for _ in range(10):v=fn()
 tt.append((time.perf_counter()-t)*100)
results['channels']={'old_ms':tt[0],'cache_ms':tt[1],'equal':bool(np.array_equal(S.channels(fr,bg,prev),cache(fr,prev)))}
(r/'benchmark.json').write_text(json.dumps(results,indent=2));print(results,flush=True);src.close()
