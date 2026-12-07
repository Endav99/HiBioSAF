"""Patient-level cross-validation, few-shot adaptation and checkpointed inference."""
from pathlib import Path
import copy, json, time
import numpy as np
import pandas as pd
import torch
from .config import set_seed,device_for
from .data.trees import AttributeTree,load_prototypes
from .data.dataset import CohortData,FoldTransform,PatientDataset,few_shot_indices
from .models.hibiosaf import HiBioSAF
from .models.survival import joint_loss
from .metrics import concordance,integrated_auc

class Experiment:
    def __init__(self,cfg):
        self.cfg=copy.deepcopy(cfg); self.cohort=cfg['cohort']; root=Path(cfg['data_root']); self.folder=root/self.cohort; mc=cfg['model']; self.mode=mc['prompt_mode']
        self.pat=AttributeTree.read(root/cfg['pat_workbook'],self.cohort,'p',cfg['allow_example_trees']); self.gat=AttributeTree.read(root/cfg['gat_workbook'],self.cohort,'g',cfg['allow_example_trees'])
        self.genes=self.gat.gene_ids
        self.t_p=load_prototypes(self.folder/cfg.get('prototype_dir','prototypes')/f'pat_{self.mode}.pt',self.pat,self.mode)
        self.t_g=load_prototypes(self.folder/cfg.get('prototype_dir','prototypes')/f'gat_{self.mode}.pt',self.gat,self.mode)
        self.data=CohortData(self.folder,self.genes,mc['D_p']); self.device=device_for(cfg['train']['device'])
    def model(self):return HiBioSAF(self.pat,self.gat,self.genes,self.t_p,self.t_g,self.cfg['model']).to(self.device)
    def identity(self):return {'cohort':self.cohort,'genes':self.genes,'pat_fingerprint':self.pat.fingerprint(),'gat_fingerprint':self.gat.fingerprint()}
    def checkpoint(self,model,transform,epoch,folder,train_ids):
        path=Path(folder)/f'epoch_{epoch:03}.pt'; torch.save(dict(state_dict=model.state_dict(),transform=transform.state(),config=self.cfg,epoch=epoch,train_ids=train_ids,**self.identity()),path);return path

def transfer_weights(model,checkpoint,genes):
    """Transfer compatible mappings; copy shared eta by standardized gene ID, reset head."""
    src=checkpoint['state_dict']; target=model.state_dict(); copied=[]
    for k in target:
        if k.startswith('survival.') or k=='genomic.eta.weight':continue
        if k in src and target[k].shape==src[k].shape:target[k]=src[k];copied.append(k)
        else:raise ValueError(f'Incompatible shared parameter: {k}')
    lookup={g:i for i,g in enumerate(checkpoint['genes'])}; shared=[(i,lookup[g]) for i,g in enumerate(genes) if g in lookup]
    for i,j in shared:target['genomic.eta.weight'][i]=src['genomic.eta.weight'][j]
    model.load_state_dict(target);return len(shared)

def fit(exp,train_idx,folder,init=None,epochs=None,lr=None):
    cfg=exp.cfg; tc=cfg['train']; folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    train_idx=np.asarray(train_idx); transform=FoldTransform.fit(exp.data,train_idx,cfg['model']['K']); ds=PatientDataset(exp.data,train_idx,transform)
    model=exp.model()
    if init is not None: print('Transferred gene identities:',transfer_weights(model,init,exp.genes))
    opt=torch.optim.AdamW(model.parameters(),lr=lr or tc['lr'],weight_decay=tc['weight_decay']); use_amp=tc['amp'] and exp.device.type=='cuda'; scaler=torch.amp.GradScaler('cuda',enabled=use_amp)
    epochs=epochs or tc['epochs']; acc=tc['accumulation']; rng=np.random.default_rng(cfg['seed']); history=[]
    for epoch in range(1,epochs+1):
        model.train(); order=rng.permutation(len(ds)); totals=[]; opt.zero_grad(set_to_none=True)
        for start in range(0,len(order),acc):
            chunk=order[start:start+acc]
            for j in chunk:
                b=ds[int(j)]
                with torch.autocast(device_type=exp.device.type,enabled=use_amp):
                    out=model(b['H_p'].to(exp.device),b['X_g'].to(exp.device)); L,Ls,La=joint_loss(out,b['y'],b['delta'],tc['lambda_align'])
                if not torch.isfinite(L):raise RuntimeError('Non-finite loss')
                scaler.scale(L/len(chunk)).backward(); totals.append([L.item(),Ls.item(),La.item()])
            scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
        means=np.mean(totals,axis=0); history.append(dict(epoch=epoch,loss=means[0],survival=means[1],alignment=means[2]))
        if epoch in tc['save_epochs'] or epoch==epochs:exp.checkpoint(model,transform,epoch,folder,[exp.data.ids[i] for i in train_idx])
        print(f'{folder.name} epoch {epoch:03}/{epochs}: loss={means[0]:.5f}')
    pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
    return model,transform

@torch.inference_mode()
def predict(exp,model,transform,indices,folder=None,explain=False):
    model.eval();ds=PatientDataset(exp.data,indices,transform); rows=[]
    if folder:folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    for j in range(len(ds)):
        b=ds[j];out=model(b['H_p'].to(exp.device),b['X_g'].to(exp.device),explain=explain)
        row=dict(patient_id=b['patient_id'],time_months=b['time'],event=b['delta'],risk=float(out['risk']))
        row.update({f'S_{k+1}':float(s) for k,s in enumerate(out['S_hat'])});rows.append(row)
        if folder and explain:
            keys=('A_p','A_g','S','Y','R','omega_p','omega_g','patch_attention','gene_attention','abmil_attention','hazards','S_hat')
            values={k:out[k].float().cpu().numpy() for k in keys if k in out and out[k] is not None}
            # Spatial provenance: order is exactly the same as the concatenated bag.
            _,coords,slide_ids,patch_sizes=exp.data.bag(b['index'],with_coords=True)
            np.savez_compressed(folder/f"{j:05d}.npz",patient_id=b['patient_id'],coords=coords,slide_ids=slide_ids,patch_sizes=patch_sizes,**values)
    df=pd.DataFrame(rows)
    if folder:df.to_csv(folder/'predictions.csv',index=False)
    return df

def evaluate(exp,train_idx,test_idx,model,transform,folder,explain=False):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    train=predict(exp,model,transform,train_idx);test=predict(exp,model,transform,test_idx,folder/'representations' if explain else None,explain)
    train.to_csv(folder/'train_predictions.csv',index=False)
    median=float(train.risk.median());test['risk_group']=np.where(test.risk>median,'High Risk','Low Risk');test['train_median']=median
    # Training-fold percentiles permit ordering across folds without fitting on test outcomes.
    ref=np.sort(train.risk.to_numpy());test['risk_percentile']=np.searchsorted(ref,test.risk.to_numpy(),side='right')/len(ref)
    test.to_csv(folder/'predictions.csv',index=False)
    c=concordance(test.time_months,test.event,test.risk)
    mc=exp.cfg['metrics'];grid=np.linspace(mc['auc_start'],mc['auc_end'],mc['auc_points'])
    iauc,auc=integrated_auc(train.time_months,train.event,test.time_months,test.event,test.risk,grid)
    pd.DataFrame({'time_months':grid,'auc':auc}).to_csv(folder/'time_auc.csv',index=False)
    return dict(c_index=c,iAUC=iauc,n_train=len(train_idx),n_test=len(test_idx))

def cross_validate(cfg,run_dir,source_checkpoint=None,scratch=False,explain=False,fold_only=None):
    exp=Experiment(cfg);run_dir=Path(run_dir);run_dir.mkdir(parents=True,exist_ok=True)
    data=exp.data; source=torch.load(source_checkpoint,map_location='cpu',weights_only=True) if source_checkpoint else None
    if source is not None and source['cohort']==exp.cohort:raise ValueError('Cross-cancer transfer requires different cohorts')
    if fold_only is not None and not 0<=fold_only<cfg['train']['folds']:raise ValueError('fold out of range')
    stats=[];all_predictions=[];all_splits=[]
    for fold,(train_idx,test_idx) in enumerate(data.folds(cfg['train']['folds'],cfg['seed'])):
        if fold_only is not None and fold!=fold_only:continue
        set_seed(cfg['seed']+fold); transfer=source is not None or scratch
        if transfer:train_idx=few_shot_indices(data,train_idx,cfg['transfer']['fraction'],cfg['seed']+fold)
        folder=run_dir/f'fold_{fold}';folder.mkdir(exist_ok=True)
        split=dict(train=[data.ids[i] for i in train_idx],test=[data.ids[i] for i in test_idx]);(folder/'split.json').write_text(json.dumps(split,indent=2))
        all_splits.append(dict(fold=fold,**split)); model,transform=fit(exp,train_idx,folder,source,epochs=cfg['transfer']['epochs'] if transfer else None,lr=cfg['transfer']['lr'] if transfer else None)
        stats.append(dict(fold=fold,**evaluate(exp,train_idx,test_idx,model,transform,folder,explain)))
        pred=pd.read_csv(folder/'predictions.csv');pred['fold']=fold;all_predictions.append(pred)
    df=pd.DataFrame(stats);df.to_csv(run_dir/'fold_metrics.csv',index=False);pd.concat(all_predictions,ignore_index=True).to_csv(run_dir/'oof_predictions.csv',index=False)
    summary={}
    for k in ('c_index','iAUC'):
        v=df[k]; summary[k]={'mean':float(v.mean()) if v.notna().all() else None,'std':float(v.std(ddof=1)) if len(v)>1 and v.notna().all() else None,'valid_folds':int(v.notna().sum())}
    (run_dir/'summary.json').write_text(json.dumps(summary,indent=2));(run_dir/'splits.json').write_text(json.dumps(all_splits,indent=2));(run_dir/'config.json').write_text(json.dumps(cfg,indent=2))
    return summary

def pretrain(cfg,folder):
    set_seed(cfg['seed']);exp=Experiment(cfg);fit(exp,np.arange(len(exp.data.ids)),folder)

def restore(checkpoint):
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True); exp=Experiment(ck['config'])
    if any(ck[k]!=v for k,v in exp.identity().items()):raise ValueError('Checkpoint data/tree identity mismatch')
    model=exp.model();model.load_state_dict(ck['state_dict']);transform=FoldTransform(**ck['transform']);return exp,model,transform,ck
