"""Discrete-time hazards and numerically stable right-censored NLL."""
import torch
from torch import nn
from torch.nn import functional as F

class SurvivalHead(nn.Module):
    def __init__(self,D_f,K):
        super().__init__(); self.W_r=nn.Linear(D_f,K)
    def forward(self,z_f):
        logits=self.W_r(z_f).float(); hazards=logits.sigmoid()
        S_hat=torch.exp(F.logsigmoid(-logits).cumsum(-1))
        # eq:survival_prediction. risk definition is an implementation choice (not a manuscript equation).
        return dict(logits=logits,hazards=hazards,S_hat=S_hat,risk=-S_hat.sum(-1))

def survival_nll(logits,y,delta):
    # eq:survival_loss, y is zero-based in code, delta=1 observed event.
    logits=logits.float().reshape(-1,logits.shape[-1]); y=torch.as_tensor(y,device=logits.device,dtype=torch.long).reshape(-1); delta=torch.as_tensor(delta,device=logits.device,dtype=torch.long).reshape(-1)
    if len(y)!=len(logits) or len(delta)!=len(y) or (y<0).any() or (y>=logits.shape[-1]).any() or ((delta!=0)&(delta!=1)).any(): raise ValueError('Invalid survival targets')
    log_S=torch.cat([torch.zeros_like(logits[:,:1]),F.logsigmoid(-logits).cumsum(-1)],dim=-1)
    log_h=F.logsigmoid(logits).gather(1,y[:,None]).squeeze(1)
    return -(delta*log_h+log_S.gather(1,(y+1-delta)[:,None]).squeeze(1)).mean()

def joint_loss(out,y,delta,lambda_align):
    L_surv=survival_nll(out['logits'],y,delta)
    L_align=out['L_align']; return L_surv+lambda_align*L_align,L_surv,L_align
