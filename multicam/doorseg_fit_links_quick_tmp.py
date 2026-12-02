import json,pickle,time,numpy as np
from dataclasses import replace
from sklearn.ensemble import RandomForestClassifier
import door_seg as S
from door_seg_track import Tracker,Config,centre
from door_seg_link_model import features,LearnedTracker
r=S.ROOT/'data/quality_backups/doorseg_quick';datasets={};xx=[];yy=[];split=[]
for f in sorted(r.glob('door_*_appearance.pkl')):
 d=pickle.load(f.open('rb'));rows=[];past=[]
 for tick,pp,gg in d['records']:
  up=lambda z:(np.unpackbits(z[0],count=184*320).reshape(184,320).astype(bool),*z[1:])
  p=[up(z) for z in pp if z[2]>=.4];g=[up(z) for z in gg];mm=S._match([z[0] for z in p],[z[0] for z in g]);labels={i:g[j][2] for i,j,_ in mm};rows.append((tick,p,g))
  for ta,pa,la in (past[-3:] if tick%3==0 else []):
   gap=tick-ta
   if gap>3:continue
   for i,a in enumerate(pa):
    if i not in la:continue
    for j,b in enumerate(p):
     if j not in labels:continue
     h=max(16.,min(a[1][3]-a[1][1],b[1][3]-b[1][1]))
     if np.linalg.norm(centre(a[1])-centre(b[1]))>.8*h:continue
     ft=features(a,b,gap)
     if ft[1]>.8 and max(ft[4:6])<.1:continue
     xx.append(ft);yy.append(la[i]==labels[j]);split.append(d['tag'].endswith('18720') and 3500<=tick<4100)
  past.append((tick,p,labels));past=past[-3:]
 datasets[d['tag']]=rows
 print('loaded',d['tag'],'pairs',len(yy),flush=True)
x=np.array(xx);y=np.array(yy);val=np.array(split);print('pairs',len(y),'positive',sum(y),'held',sum(val),flush=True)
m=RandomForestClassifier(n_estimators=48,max_depth=6,min_samples_leaf=15,class_weight='balanced',random_state=1,n_jobs=2).fit(x[~val],y[~val]);pr=m.predict_proba(x[val])[:,1]
report={'pairs':len(y),'positives':int(y.sum()),'held_pairs':int(val.sum()),'pair_validation':{}}
for threshold in (.7,.8,.9,.97):
 q=pr>=threshold;yt=y[val];report['pair_validation'][str(threshold)]={'tp':int((q&yt).sum()),'fp':int((q&~yt).sum()),'fn':int((~q&yt).sum())}
report['replay']={}
for name,make in [('b2',lambda:Tracker()),('learn_07',lambda:LearnedTracker(m,threshold=.7)),('learn_08',lambda:LearnedTracker(m,threshold=.8)),('learn_09',lambda:LearnedTracker(m,threshold=.9)),('learn_097',lambda:LearnedTracker(m,threshold=.97))]:
 stats={}
 for tag,rows in datasets.items():
  tr=make();prev={};owners={};last=None;total=correct=wrong=0;t0=time.perf_counter()
  for tick,p,g in rows:
   if last is not None and tick-last!=1:tr=make();prev={};owners={}
   last=tick;linked=tr.update(tick,p);mm=S._match([z[0] for z in p],[z[0] for z in g]);now={g[j][2]:linked[i][0] for i,j,_ in mm}
   if tag.endswith('18720') and 3500<=tick<4100:
    for who,pid in now.items():
     if who in prev:total+=1;correct+=int(prev[who]==pid)
     wrong+=int(pid in owners and owners[pid]!=who)
   for who,pid in now.items():owners.setdefault(pid,who)
   prev=now
  stats[tag]={'total':total,'continued':correct,'broken':total-correct,'wrong':wrong,'s':time.perf_counter()-t0};print(name,tag,stats[tag],flush=True)
 report['replay'][name]=stats
with (r/'link_model.pkl').open('wb') as f:pickle.dump(m,f)
(r/'link_model_report.json').write_text(json.dumps(report,indent=2));print(report['pair_validation'],flush=True)
