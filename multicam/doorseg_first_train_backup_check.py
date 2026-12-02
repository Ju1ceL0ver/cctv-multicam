import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['OMP_NUM_THREADS']='2'
from pathlib import Path
import torch,hashlib,json,shutil
assert not torch.cuda.is_initialized()
def blocked(*a,**k):raise RuntimeError('CPU proof forbids CUDA init')
torch.cuda._lazy_init=blocked;torch._C._cuda_init=blocked
from door_seg_sequence_state import metadata
r=Path(__file__).resolve().parent;run=r/'runs/doorseg_sequence_full_20261011'
s=torch.load(run/'last.pt',map_location='cpu',weights_only=False);metadata(s)
assert s['step']>20604 and s['precision']=='bf16' and s['sequence_recipe']['loss_precision']=='fp32'
b=torch.load(run/'best.pt',map_location='cpu',weights_only=False)
assert b['step']==20604
changed={k:float((v-b['model']['temporal'][k]).abs().max()) for k,v in s['model']['temporal'].items() if v.is_floating_point()}
assert any(v>0 for k,v in changed.items() if k.startswith('fingerprint'))
assert any(v>0 for k,v in changed.items() if not k.startswith('fingerprint'))
heads=s['opt']['param_groups'][1]['params'];headmoments=[p for p in heads if p in s['opt']['state']]
assert len(headmoments)==18
h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
source=r/'data/quality_backups/doorseg_c_kaggle_final_20261010/last_085f995430fb.pt'
assert h(source)=='085f995430fbe3a973c9a9f460460be9e61f41cda6b02bc432abb4f03ac24ae8'
sha=h(run/'last.pt');out=r/'data/quality_backups/doorseg_sequence_first_training_20261011';out.mkdir(exist_ok=True)
p=out/('step%d_%s.pt'%(s['step'],sha[:12]));shutil.copy2(run/'last.pt',p);assert h(p)==sha
report={'step':s['step'],'precision':s['precision'],'loss_precision':s['sequence_recipe']['loss_precision'],'model_optimizer_finite':True,'head_optimizer_states':len(headmoments),'head_parameters':len(heads),'head_max_abs_change':changed,'source_unchanged':True,'snapshot':str(p.relative_to(r)),'sha256':sha,'bytes':p.stat().st_size,'cuda_initialized':torch.cuda.is_initialized()}
assert not report['cuda_initialized'];(out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report))
