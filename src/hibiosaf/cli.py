import argparse,copy,json
from pathlib import Path
from .config import load_config,COHORTS
from .engine import cross_validate,pretrain,restore,predict

def main():
    p=argparse.ArgumentParser(prog='hibiosaf');p.add_argument('--config',default='configs/default.yaml');p.add_argument('--cohort',choices=COHORTS);p.add_argument('--device');p.add_argument('--allow-example-trees',action='store_true')
    sub=p.add_subparsers(dest='cmd',required=True)
    for name in ('train','pretrain','transfer'):
        s=sub.add_parser(name);s.add_argument('--run-dir',required=True);s.add_argument('--variant');s.add_argument('--prompt-mode',choices=['hierarchy','static','flat','name','template','single']);s.add_argument('--genomic-encoder');s.add_argument('--h',type=int);s.add_argument('--tau-f',type=float);s.add_argument('--lambda-align',type=float);s.add_argument('--epochs',type=int)
        if name!='pretrain':s.add_argument('--fold',type=int);s.add_argument('--explain',action='store_true')
        if name=='transfer':g=s.add_mutually_exclusive_group(required=True);g.add_argument('--source-checkpoint');g.add_argument('--scratch',action='store_true')
    s=sub.add_parser('encode-trees');s.add_argument('--modality',choices=['p','g','both'],default='both');s.add_argument('--backend',choices=['conch','hf','clip','plip']);s.add_argument('--model-id');s.add_argument('--prompt-mode',choices=['hierarchy','static','flat','name','template','single']);s.add_argument('--text-dim',type=int)
    sub.add_parser('extract-wsi')
    s=sub.add_parser('build-trees');s.add_argument('--diagnosis',required=True);s.add_argument('--annotations',required=True);s.add_argument('--outdir',required=True);s.add_argument('--model-id',required=True,help='API model identifier available to your account')
    s=sub.add_parser('predict');s.add_argument('--checkpoint',required=True);s.add_argument('--outdir',required=True);s.add_argument('--patients',nargs='*');s.add_argument('--explain',action='store_true')
    args=p.parse_args();cfg=load_config(args.config)
    if args.cohort:cfg['cohort']=args.cohort
    if args.device:cfg['train']['device']=args.device
    if args.allow_example_trees:cfg['allow_example_trees']=True
    for k in ('variant','prompt_mode','genomic_encoder','h','tau_f'):
        value=getattr(args,k,None)
        if value is not None:cfg['model'][k]=value
    if getattr(args,'lambda_align',None) is not None:cfg['train']['lambda_align']=args.lambda_align
    if getattr(args,'epochs',None) is not None:cfg['transfer' if args.cmd=='transfer' else 'train']['epochs']=args.epochs
    if args.cmd=='train':print(json.dumps(cross_validate(cfg,args.run_dir,explain=args.explain,fold_only=args.fold),indent=2))
    elif args.cmd=='pretrain':pretrain(cfg,args.run_dir)
    elif args.cmd=='transfer':print(json.dumps(cross_validate(cfg,args.run_dir,args.source_checkpoint,args.scratch,args.explain,args.fold),indent=2))
    elif args.cmd=='encode-trees':
        from .data.preprocess import encode_trees
        if args.text_dim:
            if args.modality=='both':p.error('--text-dim requires a single modality')
            cfg['model'][f'D_t_{args.modality}']=args.text_dim
        encode_trees(cfg,args.modality,args.backend,args.model_id)
    elif args.cmd=='extract-wsi':
        from .data.preprocess import extract_wsi
        extract_wsi(cfg)
    elif args.cmd=='build-trees':
        from .data.build_trees import generate_trees
        generate_trees(cfg['cohort'],args.diagnosis,args.annotations,args.outdir,args.model_id)
    elif args.cmd=='predict':
        exp,model,transform,ck=restore(args.checkpoint);indices=[exp.data.ids.index(i) for i in args.patients] if args.patients else list(range(len(exp.data.ids)))
        predict(exp,model,transform,indices,args.outdir,args.explain)
if __name__=='__main__':main()
