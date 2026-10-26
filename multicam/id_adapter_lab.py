"""26.10 offline lab: a small residual low-rank adapter on the frozen TransReID+CSCI event-view features, trained on
one labelled day (supervised contrastive over views of different events), scored on another day with door_presence.
First try (train 20.10 agent labels = owner on 153/153 pairs, 130 events / 37 people; test 21.10 owner): median gap
true-vs-best-other 0.39 -> 0.54, top-1 22/23 -> 23/23, but on 24.10 it changes 8 links and at least one is wrong
(14:27 <- 12:55). Not live. Re-run when the owner has answered more days (/visitpairs, /idcheck).
usage: id_adapter_lab.py SCRATCH  (folders xDAY with ev/<key>/manifest.json, live_features.npz, roles.jsonl, events.json)"""
import json,sys,os,numpy as np,torch
sys.path.insert(0,'/Users/aleksejzagorskij/cctv-multicam/multicam')
import door_presence as DP, door_identity as DI
torch.manual_seed(0);np.random.seed(0)
def load(folder,labels):
    F=dict(np.load(f'{folder}/live_features.npz'));ev=sorted([e for e in json.load(open(f'{folder}/events.json')) if e.get('engine')=='doorseg_c+zones'],key=lambda e:e['t'])
    key=lambda e:'%s_%s_%.1f'%(e['kind'],e['clock'][11:19].replace(':',''),float(e['t']))
    R={}
    for l in open(f'{folder}/roles.jsonl'):
        x=json.loads(l);R[x['key']]=x.get('role') if x.get('role') in ('staff','customer') else None
    out=[]
    for e in ev:
        k=key(e);mp=f'{folder}/ev/{k}/manifest.json';X=None
        if os.path.exists(mp):
            x=[np.r_[np.sqrt(.5)*F['c_'+v['sha256']],np.sqrt(.5)*F['s_'+v['sha256']]] for v in json.load(open(mp))['views'] if 'c_'+v['sha256'] in F]
            X=np.array(x,np.float32) if x else None
        out.append(dict(key=k,t=e['t'],kind=e['kind'],w=e['w'],role=R.get(k),X=X,person=labels(k,e)))
    return out
class Ad(torch.nn.Module):
    def __init__(s,d=4864,r=64):
        super().__init__();s.A=torch.nn.Parameter(torch.randn(d,r)*.01);s.B=torch.nn.Parameter(torch.zeros(r,d))
    def forward(s,x):
        y=x+(x@s.A)@s.B;return torch.nn.functional.normalize(y,dim=-1)
def train(evs,steps=300,r=64,lr=1e-3,wd=1e-3,tau=.1):
    X=[];P=[];E=[]
    for i,e in enumerate(evs):
        if e['X'] is None or e['person'] is None:continue
        for v in e['X']:X.append(v);P.append(e['person']);E.append(i)
    X=torch.tensor(np.array(X));P=np.array(P);E=np.array(E)
    pos=torch.tensor((P[:,None]==P[None,:])&(E[:,None]!=E[None,:]))
    same_ev=torch.tensor(E[:,None]==E[None,:])
    m=Ad(X.shape[1],r);opt=torch.optim.Adam(m.parameters(),lr=lr,weight_decay=wd)
    for it in range(steps):
        z=m(X);S=z@z.T/tau
        S=S.masked_fill(same_ev,-1e9)                 # views of the same event: neither positive nor negative
        lp=S-torch.logsumexp(S,dim=1,keepdim=True)
        has=pos.any(1)
        loss=-(lp*pos).sum(1)[has]/pos.sum(1)[has]
        loss=loss.mean();opt.zero_grad();loss.backward();opt.step()
    return m
def score(evs,m,thr,margin=.06):
    V={}
    for e in evs:
        if e['X'] is not None:
            V[e['key']]=m(torch.tensor(e['X'])).detach().numpy() if m else e['X']
    r=DP.match([dict(key=e['key'],t=e['t'],kind=e['kind'],w=e['w'],role=e['role']) for e in evs],V,thr,margin)
    own={e['key']:e['person'] for e in evs};ok=bad=0
    for x in r:
        if x['event'].startswith('out') and x['entry_event'] and x['entry_event']!=x['event']:
            a,b=own.get(x['event']),own.get(x['entry_event'])
            if a is None or b is None:continue
            ok+=a==b;bad+=a!=b
    orph=sum(1 for x in r if x['event'].startswith('out') and not x['person'])
    return ok,bad,orph
S=sys.argv[1]
mine={**json.load(open(f'{S}/x20261020/claude_labels.json'))['events'],**json.load(open(f'{S}/x20261020/claude_labels_evening.json'))['events']}
tr=load(f'{S}/x20261020',lambda k,e:mine.get(k))
O=json.load(open(f'{S}/x20261021/people_answers.json'))
te=load(f'{S}/x20261021',lambda k,e:(lambda a:None if a in (None,'x') else str(a))(O.get('%.1f'%e['t'])))
print('train events with person',sum(e['person'] is not None for e in tr),'test',sum(e['person'] is not None for e in te))
for thr in (.55,.6,.65,.7):print('base thr',thr,'train',score(tr,None,thr),'test',score(te,None,thr))
for r,steps in ((32,200),(64,300),(64,600)):
    m=train(tr,steps=steps,r=r)
    with torch.no_grad():
        for thr in (.5,.55,.6,.65,.7,.75):print('adapter r%d s%d thr'%(r,steps),thr,'train',score(tr,m,thr),'test',score(te,m,thr))
