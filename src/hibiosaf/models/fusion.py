"""Semantic association-guided adaptive gated fusion."""
import math
import torch
from torch import nn
from .encoders import mlp

class AdaptiveGatedFusion(nn.Module):
    def __init__(self,D,D_f,tau_f,epsilon,dropout):
        super().__init__(); self.D=D; self.tau_f=tau_f; self.epsilon=epsilon
        if tau_f<=0 or epsilon<=0: raise ValueError('Invalid fusion temperature or epsilon')
        self.f_c=mlp(2*D,D,dropout); self.W_f_p=nn.Linear(D,D,bias=False); self.W_f_g=nn.Linear(D,D,bias=False)
        self.W_u_p=nn.Linear(D,D,bias=False); self.W_u_g=nn.Linear(D,D,bias=False); self.f_o=mlp(3*D,D_f,dropout)
    def forward(self,A_p,A_g,S,context=True,norm_balance=True,consensus_guidance=True):
        # eq:joint_semantic_weights, eq:marginal_semantic_weights
        R=(S.float().flatten()/self.tau_f).softmax(dim=0).reshape_as(S); beta_p=R.sum(dim=0); beta_g=R.sum(dim=1)
        # eq:consensus_semantic_representation
        c=self.f_c(torch.cat([A_p.T @ beta_p,A_g.T @ beta_g],-1))
        # eq:consensus_guided_gating
        if consensus_guidance:
            omega_p=(A_p @ self.W_f_p(c)/math.sqrt(self.D)).float().softmax(dim=0); omega_g=(A_g @ self.W_f_g(c)/math.sqrt(self.D)).float().softmax(dim=0)
        else:
            omega_p=torch.full_like(beta_p,1/len(beta_p)); omega_g=torch.full_like(beta_g,1/len(beta_g))
        # eq:complementary_feature_fusion
        f=self.W_u_p(A_p.T @ omega_p)+self.W_u_g(A_g.T @ omega_g)
        # eq:norm_adaptive_integration; compute in FP32 for stability.
        scale=(c.float().norm()/(f.float().norm()+self.epsilon)).clamp(max=1.) if norm_balance else c.new_ones(())
        m=c+scale*f
        # eq:dual_modal_context_preservation, eq:final_multimodal_representation
        bar_a_p=A_p.mean(0); bar_a_g=A_g.mean(0)
        z_f=self.f_o(torch.cat([m,bar_a_p if context else torch.zeros_like(bar_a_p),bar_a_g if context else torch.zeros_like(bar_a_g)],-1))
        return dict(z_f=z_f,R=R,beta_p=beta_p,beta_g=beta_g,c=c,omega_p=omega_p,omega_g=omega_g,f=f,m=m,scale=scale,bar_a_p=bar_a_p,bar_a_g=bar_a_g)
