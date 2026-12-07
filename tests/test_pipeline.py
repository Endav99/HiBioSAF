from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import h5py
import torch
from hibiosaf.config import load_config
from hibiosaf.data.trees import AttributeTree
from hibiosaf.engine import cross_validate,restore,predict
ROOT=Path(__file__).resolve().parents[1]
def test_fivefold_pipeline(tmp_path):
    torch.set_num_threads(1);rng=np.random.default_rng(24);root=tmp_path/'data';tree_dir=root/'attribute_trees';tree_dir.mkdir(parents=True)
    for k in ('PAT','GAT'):shutil.copy(ROOT/'datasets/attribute_trees'/f'{k}.xlsx',tree_dir)
    folder=root/'BLCA'
    for d in ('clinical','features','omics','prototypes'):(folder/d).mkdir(parents=True)
    pat=AttributeTree.read(tree_dir/'PAT.xlsx','BLCA','p',True);gat=AttributeTree.read(tree_dir/'GAT.xlsx','BLCA','g',True)
    for tree,k,dim in [(pat,'pat',10),(gat,'gat',11)]:
        torch.save(dict(features=torch.nn.functional.normalize(torch.randn(len(tree.nodes),dim),dim=-1),fingerprint=tree.fingerprint(),mode='hierarchy',node_ids=[n.node_id for n in tree.nodes]),folder/'prototypes'/f'{k}_hierarchy.pt')
    rows=[]
    for i in range(30):
        pid=f'TEST-{i:03d}';f=f'features/{pid}.h5';g=f'omics/{pid}.csv'
        with h5py.File(folder/f,'w') as h:
            h['features']=rng.normal(size=(8+i%3,12)).astype('f4');h['coords']=np.c_[np.arange(8+i%3)*256,np.zeros(8+i%3,dtype=int)];h.attrs['patch_size_level0']=256;h.attrs['slide_id']=pid
        pd.DataFrame({'gene_id':gat.gene_ids,'EXP':rng.normal(size=len(gat.gene_ids)),'CNV':rng.normal(size=len(gat.gene_ids)),'MUT':rng.integers(0,2,len(gat.gene_ids))}).to_csv(folder/g,index=False);rows.append([pid,5+4*i,i%2,f,g])
    pd.DataFrame(rows,columns=['patient_id','time_months','event','feature_files','omics_file']).to_csv(folder/'clinical/patients.csv',index=False)
    cfg=load_config(ROOT/'configs/default.yaml');cfg.update(data_root=str(root),allow_example_trees=True);cfg['model'].update(D_p=12,D_t_p=10,D_t_g=11,D_g=8,d_a=8,d_p=8,d_g=8,D=8,D_f=8,omics_hidden=4,gene_identity_dim=4,dropout=0.)
    cfg['train'].update(epochs=1,device='cpu',amp=False,save_epochs=[1]);cfg['metrics'].update(auc_start=30,auc_end=60,auc_points=3)
    out=tmp_path/'outputs';cross_validate(cfg,out,explain=True);pred=pd.read_csv(out/'oof_predictions.csv');assert len(pred)==30 and pred.patient_id.nunique()==30
    exp,model,transform,ck=restore(out/'fold_0/epoch_001.pt');hold=pred[pred.fold==0];assert not set(ck['train_ids'])&set(hold.patient_id)
    pred2=predict(exp,model,transform,[exp.data.ids.index(i) for i in hold.patient_id]);assert np.allclose(pred2.risk,hold.risk,atol=1e-6)
    assert len(list((out/'fold_0/representations').glob('*.npz')))==6
