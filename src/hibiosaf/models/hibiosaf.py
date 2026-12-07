"""HiBioSAF single-patient forward, variable-sized bags and attribute trees."""
import torch
from torch import nn
from .encoders import GatedABMIL,GenomicEncoder,mlp
from .knowledge import HierarchicalKnowledgeInteraction
from .alignment import SemanticAlignment
from .fusion import AdaptiveGatedFusion
from .survival import SurvivalHead

VARIANTS=('full','baseline','add_p_hki','add_g_hki','add_bp','add_bp_align','no_p_hki','no_g_hki','no_top_down','no_alignment_loss','no_context','no_norm_balance','no_consensus')

class HiBioSAF(nn.Module):
    def __init__(self,pat,gat,genes,t_p,t_g,cfg):
        super().__init__(); self.cfg=dict(cfg); self.pat=pat; self.gat=gat; self.genes=list(genes)
        v=cfg['variant']; self.variant=v
        if v not in VARIANTS: raise ValueError(v)
        D_p,D_g,d_p,d_g,D,D_f=(cfg[x] for x in ('D_p','D_g','d_p','d_g','D','D_f'))
        if t_p.shape!=(len(pat.nodes),cfg['D_t_p']) or t_g.shape!=(len(gat.nodes),cfg['D_t_g']): raise ValueError('Prototype dimensions do not match configuration')
        self.register_buffer('t_p',t_p,persistent=False); self.register_buffer('t_g',t_g,persistent=False)
        self.abmil=GatedABMIL(D_p,cfg['d_a'])
        self.genomic=GenomicEncoder(len(genes),D_g,cfg['omics_hidden'],cfg['gene_identity_dim'],cfg['dropout'],cfg['genomic_encoder'])
        self.use_p=v not in ('baseline','add_g_hki','no_p_hki'); self.use_g=v not in ('baseline','add_p_hki','no_g_hki')
        self.use_fusion=not v.startswith('add_') and v!='baseline'; self.use_align=self.use_fusion or v=='add_bp_align'
        self.compute_align=self.use_align and v!='no_alignment_loss'
        if self.use_p:self.p_hki=HierarchicalKnowledgeInteraction(pat,D_p,cfg['D_t_p'],d_p)
        else:self.p_raw=nn.Linear(D_p,d_p,bias=False)
        if self.use_g:self.g_hki=HierarchicalKnowledgeInteraction(gat,D_g,cfg['D_t_g'],d_g,genes)
        else:self.g_raw=nn.Linear(D_g,d_g,bias=False)
        if self.use_align:self.alignment=SemanticAlignment(d_p,d_g,D,cfg['h'],cfg['tau'])
        if self.use_fusion:self.fusion=AdaptiveGatedFusion(D,D_f,cfg['tau_f'],cfg['epsilon'],cfg['dropout'])
        else:self.concat=mlp(2*D if self.use_align else d_p+d_g,D_f,cfg['dropout'])
        self.survival=SurvivalHead(D_f,cfg['K'])
    def forward(self,H_p,X_g,explain=False):
        if H_p.ndim!=2 or H_p.shape[1]!=self.cfg['D_p'] or H_p.shape[0]==0: raise ValueError('Empty or invalid WSI patch bag')
        z_p,abmil_attention=self.abmil(H_p); H_g=self.genomic(X_g)
        mode=self.cfg['prompt_mode']; top_down=self.variant!='no_top_down'; p_info={}; g_info={}
        if self.use_p:H_tilde_p,p_info=self.p_hki(H_p,self.t_p,z_p,top_down,mode,explain)
        else:H_tilde_p=self.p_raw(H_p if self.use_fusion else z_p.unsqueeze(0))
        if self.use_g:H_tilde_g,g_info=self.g_hki(H_g,self.t_g,top_down=top_down,mode=mode,explain=explain)
        else:H_tilde_g=self.g_raw(H_g)
        out=dict(H_tilde_p=H_tilde_p,H_tilde_g=H_tilde_g,L_align=H_p.new_zeros(()))
        if self.use_align:out.update(self.alignment(H_tilde_p,H_tilde_g,self.compute_align))
        if self.use_fusion:out.update(self.fusion(out['A_p'],out['A_g'],out['S'],context=self.variant!='no_context',norm_balance=self.variant!='no_norm_balance',consensus_guidance=self.variant!='no_consensus'))
        else:
            p=out['A_p'] if self.use_align else H_tilde_p; g=out['A_g'] if self.use_align else H_tilde_g
            out['z_f']=self.concat(torch.cat([p.mean(0),g.mean(0)],-1))
        out.update(self.survival(out['z_f']))
        if explain:
            out.update(p_info=p_info,g_info=g_info,abmil_attention=abmil_attention)
            if self.use_p and self.use_g and self.use_fusion:
                out['patch_attention']=out['omega_p'] @ p_info['attribute_patch_attention']
                # Derived explanation, not an additional trainable model component.
                gene_attention=torch.zeros(len(self.genes),device=H_p.device)
                for j,v in enumerate(self.gat.attrs):
                    leaves=self.gat.children[v]; inds=[self.gat.leaf_position[l] for l in leaves]
                    gene_attention=gene_attention.scatter_add(0,self.g_hki.pi[inds],out['omega_g'][j]*g_info['child_attention'][v])
                out['gene_attention']=gene_attention
        return out
