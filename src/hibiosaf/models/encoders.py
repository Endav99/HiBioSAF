"""Pathological global pooling and gene-centric numerical encoding."""
import torch
from torch import nn

class GatedABMIL(nn.Module):
    def __init__(self,D_p,d_a):
        super().__init__()
        self.W_p=nn.Linear(D_p,d_a,bias=False); self.U_p=nn.Linear(D_p,d_a,bias=False); self.w_p=nn.Linear(d_a,1,bias=False)
    def forward(self,H_p):
        # eq:pathological_attention, eq:pathological_aggregation
        e=self.w_p(torch.tanh(self.W_p(H_p))*torch.sigmoid(self.U_p(H_p))).squeeze(-1)
        weights=e.float().softmax(dim=0)
        return (weights.to(H_p.dtype) @ H_p),weights

def mlp(in_dim,out_dim,dropout):
    return nn.Sequential(nn.Linear(in_dim,out_dim),nn.ReLU(),nn.Dropout(dropout),nn.Linear(out_dim,out_dim))

class GenomicEncoder(nn.Module):
    def __init__(self,n_genes,D_g,omics_hidden,gene_identity_dim,dropout,kind='gene_centric'):
        super().__init__()
        self.kind=kind; self.eta=nn.Embedding(n_genes,gene_identity_dim)
        self.f_m=nn.ModuleList([nn.Sequential(nn.Linear(1,omics_hidden),nn.ReLU()) for _ in range(3)]) if kind=='gene_centric' else nn.ModuleList()
        inp=3*omics_hidden+gene_identity_dim if kind=='gene_centric' else 3+gene_identity_dim
        if kind in ('gene_centric','mlp'): self.f_g=mlp(inp,D_g,dropout)
        elif kind=='linear': self.f_g=nn.Linear(inp,D_g)
        elif kind=='snn': self.f_g=nn.Sequential(nn.Linear(inp,D_g),nn.SELU(),nn.AlphaDropout(dropout),nn.Linear(D_g,D_g),nn.SELU())
        elif kind=='transformer':
            self.f_g=nn.Sequential(nn.Linear(inp,D_g),nn.TransformerEncoder(nn.TransformerEncoderLayer(D_g,4,D_g*2,dropout,batch_first=True),num_layers=1))
        else: raise ValueError(kind)
    def forward(self,X_g):
        # eq:genomic_encoding; EXP, CNV, MUT in fixed order.
        if X_g.shape != (self.eta.num_embeddings,3): raise ValueError('Gene matrix must match ordered gene vocabulary [N,3]')
        eta=self.eta.weight
        x=torch.cat([*(f(X_g[:,j:j+1]) for j,f in enumerate(self.f_m)),eta],-1) if self.kind=='gene_centric' else torch.cat([X_g,eta],-1)
        return self.f_g(x.unsqueeze(0)).squeeze(0) if self.kind=='transformer' else self.f_g(x)
