import json,pickle,numpy as np
import door_seg as S,door_side as DSD
r=S.ROOT/'data/quality_backups/doorseg_quick';tag='door_20260918_18720'
d=pickle.load((r/(tag+'_appearance.pkl')).open('rb'));side=pickle.load((r/(tag+'_side_cache.pkl')).open('rb'));oracle={}
for tick,pp,gg in d['records']:
 if tick%3:continue
 idx=[i for i,p in enumerate(pp) if p[2]>=.4]
 masks=lambda zs:[np.unpackbits(z[0],count=184*320).reshape(184,320).astype(bool) for z in zs]
 for i,j,_ in S._match(masks([pp[i] for i in idx]),masks(gg)):
  oracle[(tag,tick,idx[i])]=gg[j][2]
state=DSD.migrate(tag,d['state']);truth=DSD.events(state['sides'],state.get('merge'),state.get('noperson',[]))
valid=lambda t:any(a*.08+1<=t<(b-1)*.08-1 for a,b in d['parts'])
rows=[]
for e in truth:
 if not valid(e['t']):continue
 who='o'+str(e['person']);info=dict(e);info['windows']={}
 for name,lo,hi in [('before',-6,0),('after',0,6)]:
  raw=[v for k,v in side['raw'].items() if oracle.get(k)==who and e['t']+lo<=v[0]<e['t']+hi]
  obs=[v for k,v in side['obs'].items() if oracle.get(k)==who and e['t']+lo<=v[0]<e['t']+hi]
  votes=[z[1] for z in obs];gt=0;high=0;weak=0
  for tick,pp,gg in d['records']:
   if tick%3 or not e['t']+lo<=tick*.08<e['t']+hi:continue
   gt+=sum(z[2]==who for z in gg)
  info['windows'][name]={'teacher_present':gt,'matched_high':len(raw),'outside_votes':votes.count(0.),'inside_votes':votes.count(1.),'abstentions':votes.count(.5),'p_inside':np.median([z[5] for z in raw if z[5] is not None]).item() if any(z[5] is not None for z in raw) else None,'depth':np.median([z[1] for z in raw if z[1] is not None]).item() if any(z[1] is not None for z in raw) else None,'times':[round(z[0],2) for z in obs]}
 rows.append(info)
print(json.dumps([{**e,'windows':{n:{k:v for k,v in w.items() if k!='times'} for n,w in e['windows'].items()}} for e in rows],indent=2));(r/'side_diagnose_report.json').write_text(json.dumps(rows,indent=2))
