import json,pickle,cv2,numpy as np
import door_seg as S,door_line
r=S.ROOT/'data/quality_backups/doorseg_quick';tag='door_20260918_18720';d=pickle.load((r/(tag+'_appearance.pkl')).open('rb'));rows={k:(p,g) for k,p,g in d['records']};line=door_line.load();cap=cv2.VideoCapture(str(S.ROOT/'data/sam31_door'/tag/'cam1/video.mp4'));ims=[]
for seconds,who in [(319.44,'o3'),(326.4,'o3'),(531.12,'o0'),(538.32,'o0'),(557.28,'o4'),(562.56,'o4')]:
 k=round(seconds/.08);cap.set(cv2.CAP_PROP_POS_FRAMES,k);ok,f=cap.read();assert ok
 f=cv2.resize(f,(1280,720));p,g=rows[k]
 for z in g:
  if z[2]!=who:continue
  mask=np.unpackbits(z[0],count=184*320).reshape(184,320)[:180];mask=cv2.resize(mask,(1280,720),interpolation=cv2.INTER_NEAREST);cnts,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(f,cnts,-1,(0,255,0),2)
 cv2.line(f,tuple(map(int,line['p1'])),tuple(map(int,line['p2'])),(0,0,255),2)
 cv2.putText(f,'%s %.2fs GREEN=teacher owner ID' % (who,seconds),(10,40),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2)
 ims.append(cv2.resize(f,(640,360)))
cap.release();sheet=np.concatenate([np.concatenate(ims[i:i+2],axis=1) for i in range(0,6,2)],axis=0);cv2.imwrite(str(r/'side_cases.jpg'),sheet);print('saved')
