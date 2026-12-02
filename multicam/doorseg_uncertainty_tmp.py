import os
os.environ.update(RA_SIDE_FINAL='1',RA_DOOR_PIECES='0',RA_DOOR_LINE='1')
import pickle,json,copy,time,numpy as np
import door_seg as S,door_line,door_combo as C,door_v2 as D
r=S.ROOT/'data/quality_backups/doorseg_quick';tag='door_20260918_18720';cache=pickle.load((r/(tag+'_side_maps.pkl')).open('rb'));base=C.Live();line=base.line;dx=line['p2'][0]-line['p1'][0];dy=line['p2'][1]-line['p1'][1];band=4*(abs(dx)+abs(dy))/np.hypot(dx,dy);report={'quantization_band_px':float(band),'base_side':base.side,'variants':{}}
inside=lambda t:any(a*.08+1<=t<(b-1)*.08-1 for a,b in cache['parts'])
for name,delta in [('original',0),('quantization_guard',band)]:
 live=C.Live();live.side=copy.deepcopy(live.side);live.side['h_in']+=float(delta);live.raw=cache['raw'];live.obs={}
 for key,(t,d,top,hh,bx,p,foot) in live.raw.items():live.obs[key]=(t,door_line.side_vote(live.side,live.side.get('table'),line,d,top,hh,bx,p),foot)
 stats={}
 for tracker in ['b2','oracle']:
  ev=[e for e in live.events(None,cache['maps'][tracker]) if inside(e['t'])];m=D.match(ev,cache['truth'],6.);stats[tracker]={'counts':{kind:{k:m[kind][k] for k in ('hit','pred','true')} for kind in ('in','out')},'events':[{'kind':e['kind'],'t':e['t']} for e in ev]};print(name,tracker,stats[tracker]['counts'],flush=True)
 report['variants'][name]=stats
(r/'uncertainty_report.json').write_text(json.dumps(report,indent=2))
