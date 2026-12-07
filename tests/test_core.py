from pathlib import Path
import numpy as np
import pytest
import torch
from hibiosaf.config import load_config
from hibiosaf.data.trees import AttributeTree
from hibiosaf.models.hibiosaf import HiBioSAF,VARIANTS
from hibiosaf.models.survival import survival_nll,joint_loss
from hibiosaf.engine import transfer_weights
from hibiosaf.metrics import concordance,integrated_auc
ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(1)
def setup(cohort='BLCA',variant='full',mode='hierarchy'):
    cfg=load_config(ROOT/'configs/default.yaml')['model'];cfg.update(D_p=12,D_t_p=10,D_t_g=11,D_g=8,d_a=8,d_p=8,d_g=8,D=8,D_f=8,omics_hidden=4,gene_identity_dim=4,dropout=0.,variant=variant,prompt_mode=mode)
    pat=AttributeTree.read(ROOT/'datasets/attribute_trees/PAT.xlsx',cohort,'p',True);gat=AttributeTree.read(ROOT/'datasets/attribute_trees/GAT.xlsx',cohort,'g',True)
    tp=torch.nn.functional.normalize(torch.randn(len(pat.nodes),10),dim=-1);tg=torch.nn.functional.normalize(torch.randn(len(gat.nodes),11),dim=-1)
    return HiBioSAF(pat,gat,gat.gene_ids,tp,tg,cfg),torch.randn(20,12),torch.randn(len(gat.gene_ids),3)
def test_formula_invariants():
    model,H_p,X_g=setup();o=model(H_p,X_g,explain=True)
    assert o['A_p'].shape==(6,8) and o['A_g'].shape==(12,8)
    assert torch.allclose(o['S'],o['A_g']@o['A_p'].T)
    assert torch.all(o['Y'].sum(1)==2) and not o['Y'].requires_grad
    assert torch.allclose(o['P'].sum(1),torch.ones(12))
    for k in ('R','omega_p','omega_g','beta_p','beta_g','patch_attention','gene_attention','abmil_attention'):
        assert torch.allclose(o[k].sum(),torch.tensor(1.),atol=1e-5),k
    assert torch.allclose(o['p_info']['attribute_patch_attention'].sum(1),torch.ones(6),atol=1e-5)
    assert o['S_hat'].shape==(4,) and torch.all(o['S_hat'][1:]<=o['S_hat'][:-1])
    assert o['scale']*o['f'].norm()<=o['c'].norm()+1e-6
    loss,_,_=joint_loss(o,1,1,.1);loss.backward()
    for k in ('abmil.W_p.weight','genomic.eta.weight','p_hki.W_h.weight','g_hki.W_h.weight','alignment.W_a_g.weight','fusion.W_f_g.weight','survival.W_r.weight'):
        p=dict(model.named_parameters())[k];assert p.grad is not None and torch.isfinite(p.grad).all(),k
def test_survival_indexing():
    logits=torch.zeros(3,4);loss=survival_nll(logits,[0,1,3],[1,0,1]);assert float(loss)==pytest.approx(float(-np.log(.5)*np.mean([1,2,4])))
    assert float(survival_nll(torch.tensor([[1000.,-1000.,0.,0.]]),[1],[1]))>=0
@pytest.mark.parametrize('variant',VARIANTS)
def test_variants(variant):
    model,x,g=setup(variant=variant);o=model(x,g);loss,*_=joint_loss(o,1,0,.1);loss.backward();assert torch.isfinite(loss)
    if variant=='no_alignment_loss':assert o['L_align']==0 and 'S' in o
    if variant=='no_consensus':assert torch.allclose(o['omega_p'],torch.ones(6)/6)
@pytest.mark.parametrize('mode',['flat','static','name','template','single'])
def test_prompt_variants(mode):
    model,x,g=setup(mode=mode);o=model(x,g);assert o['A_p'].shape==(6,8) and o['A_g'].shape==(12,8)
@pytest.mark.parametrize('c',['KIRC','KIRP','LUAD','LUSC','BLCA'])
def test_workbooks(c):
    model,_,_=setup(c);assert len(model.pat.attrs)==6 and len(model.gat.children[model.gat.root])==6
    assert len(model.gat.gene_ids)<len(model.gat.leaves)
    with pytest.raises(ValueError,match='expert-approved'):AttributeTree.read(ROOT/'datasets/attribute_trees/PAT.xlsx',c,'p')
def test_gene_transfer_and_head_reset():
    src,_,_=setup('LUAD');tgt,_,_=setup('BLCA');head=tgt.survival.W_r.weight.detach().clone();src.genomic.eta.weight.data.fill_(3.)
    n=transfer_weights(tgt,{'state_dict':src.state_dict(),'genes':src.genes},tgt.genes)
    assert n==len(src.genes) and torch.all(tgt.genomic.eta.weight==3.) and torch.equal(tgt.survival.W_r.weight,head)
def test_metrics():
    t=np.array([1,2,3,4,5,6,8]);e=np.ones(len(t),int);r=-t
    assert concordance(t,e,r)==1
    auc,_=integrated_auc(t,e,t,e,r,np.array([2.,3.,4.]));assert auc==pytest.approx(1.)
