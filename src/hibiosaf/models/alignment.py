"""Adaptive semantic association mining and label-free fine-grained contrastive loss."""
import torch
from torch import nn
from torch.nn import functional as F

class SemanticAlignment(nn.Module):
    def __init__(self,d_p,d_g,D,h,tau):
        super().__init__(); self.W_a_p=nn.Linear(d_p,D,bias=False); self.W_a_g=nn.Linear(d_g,D,bias=False); self.h=h; self.tau=tau
        if h<1 or tau<=0: raise ValueError('Invalid matching parameters')
    def forward(self,H_tilde_p,H_tilde_g,compute_loss=True):
        # eq:cross_modal_projection, eq:semantic_association
        A_p=F.normalize(self.W_a_p(H_tilde_p).float(),dim=-1); A_g=F.normalize(self.W_a_g(H_tilde_g).float(),dim=-1)
        S=A_g @ A_p.T
        if compute_loss:
            if self.h>=A_p.shape[0]: raise ValueError('h must be strictly smaller than pathological token count')
            # eq:dynamic_pseudo_labels (stop-gradient), eq:semantic_matching_probability
            indices=S.detach().topk(self.h,dim=-1).indices
            Y=torch.zeros_like(S).scatter_(1,indices,1.)
            log_P=F.log_softmax(S/self.tau,dim=-1)
            # eq:cross_modal_alignment_loss, single-patient contribution
            L_align=-(Y*log_P).sum()/(self.h*A_g.shape[0]); P=log_P.exp()
        else: Y=None; P=None; L_align=S.new_zeros(())
        return dict(A_p=A_p,A_g=A_g,S=S,Y=Y,P=P,L_align=L_align)
