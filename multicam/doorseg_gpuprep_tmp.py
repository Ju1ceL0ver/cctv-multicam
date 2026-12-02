import os,json,time
os.environ['RA_DS_GLUED']='1'
import cv2,numpy as np,torch
import door_seg as S,door_seg_fast as F
cv2.setNumThreads(2);torch.set_num_threads(2)
src=S.Source(S.ROOT/'data/sam31_door/door_20260918_18720/cam1');fr=src.frames(200);bg=S.background('20260918','cam1');prev=np.zeros((S.H,S.W),np.uint8);prev[100:300,50:300]=1
with torch.inference_mode():
 asm=F.GPUChannels(bg);img=asm(fr,prev);truth=S.channels(fr,bg,prev)
 print('gpu channels exact',bool(np.array_equal(img.mul(255).round().byte().cpu().numpy()[0],truth)),flush=True)
 timing=[]
 for i in range(20):
  torch.cuda.synchronize();t=time.perf_counter();img=asm(fr,prev);torch.cuda.synchronize();timing.append(1000*(time.perf_counter()-t))
 print('prepare',np.median(timing[5:]),np.quantile(timing[5:],.9),flush=True)
 net=S.DoorSeg('cuda');net.load(torch.load(S.ROOT/'runs/doorseg_b/step8604.pt',map_location='cpu',weights_only=False)['model']);net.yolo.eval();net.off.eval()
 with torch.autocast('cuda',dtype=torch.bfloat16):ref=F.predict(net,img)
 for fused in (False,True):
  if fused:net.yolo.fuse(verbose=False)
  for dtype in (torch.bfloat16,torch.float16):
   t=[]
   with torch.autocast('cuda',dtype=dtype):
    for k in range(16):
     torch.cuda.synchronize();t0=time.perf_counter();p=F.predict(net,img);torch.cuda.synchronize()
     if k>=4:t.append(1000*(time.perf_counter()-t0))
   match=S._match([z[0] for z in ref],[z[0] for z in p]);print('mode',fused,str(dtype),np.median(t),len(ref),len(p),'iou',np.mean([z[2] for z in match]),flush=True)
src.close()
