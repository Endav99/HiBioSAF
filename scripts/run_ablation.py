"""Reproduce Table 5/7/8 experiment grids. Each configuration trains independently."""
import argparse,copy
from pathlib import Path
from hibiosaf.config import load_config
from hibiosaf.engine import cross_validate
from hibiosaf.models.hibiosaf import VARIANTS

p=argparse.ArgumentParser();p.add_argument('--config',default='configs/default.yaml');p.add_argument('--cohort',choices=['LUAD','BLCA'],required=True);p.add_argument('--group',choices=['modules','hyperparameters','prompts','genomics'],required=True);p.add_argument('--outdir',default='outputs/ablations');p.add_argument('--dry-run',action='store_true');a=p.parse_args()
base=load_config(a.config);base['cohort']=a.cohort;specs=[]
if a.group=='modules':specs=[(v,{'variant':v},{}) for v in VARIANTS]
elif a.group=='hyperparameters':
    specs=[(f'h_{h}',{'h':h},{}) for h in range(1,6)]+[(f'lambda_{x}',{},{'lambda_align':x}) for x in (0,.05,.1,.2,.3,.5)]+[(f'tau_f_{x}',{'tau_f':x},{}) for x in (.01,.05,.1,.2,.3,.5)]
elif a.group=='prompts':specs=[(m,{'prompt_mode':m},{}) for m in ('name','template','single','flat','static','hierarchy')]
else:specs=[(g,{'genomic_encoder':g},{}) for g in ('linear','mlp','snn','transformer','gene_centric')]
for name,model,train in specs:
    cfg=copy.deepcopy(base);cfg['model'].update(model);cfg['train'].update(train);path=Path(a.outdir)/a.cohort/a.group/name;print(path,model,train)
    if not a.dry_run:cross_validate(cfg,path)
