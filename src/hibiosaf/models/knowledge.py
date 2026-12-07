"""Hierarchical knowledge interaction; symbols follow the manuscript."""
import math
import torch
from torch import nn

class HierarchicalKnowledgeInteraction(nn.Module):
    def __init__(self,tree,D_q,D_t_q,d_q,genes=()):
        super().__init__(); self.tree=tree; self.q=tree.modality; self.d_q=d_q
        self.W_h=nn.Linear(D_q,d_q,bias=False); self.W_t=nn.Linear(D_t_q,d_q,bias=False)
        if self.q=='p': self.W_z=nn.Linear(D_q,d_q,bias=False)
        self.W_l=nn.Linear(2*d_q,d_q); self.W_b=nn.Linear(d_q,d_q,bias=False); self.W_d=nn.Linear(2*d_q,d_q)
        self.LN_leaf=nn.LayerNorm(d_q); self.LN_bottom=nn.LayerNorm(d_q); self.LN_top=nn.LayerNorm(d_q)
        self.register_buffer('pi',torch.tensor(tree.gene_indices(genes) if self.q=='g' else [],dtype=torch.long),persistent=False)
    def forward(self,H_q,t_q,z_p=None,top_down=True,mode='hierarchy',explain=False):
        tree=self.tree
        # eq:knowledge_projection; Linear stores transpose of row-oriented W_h.
        B=self.W_h(H_q); k=self.W_t(t_q)
        k_leaf=k[tree.leaves]; patch_attention=None
        if self.q=='p':
            # eq:pathological_leaf_interaction; normalize over patches, not leaf nodes.
            scores=(B @ (k_leaf+self.W_z(z_p)).T)/math.sqrt(self.d_q)
            patch_attention=scores.float().softmax(dim=0)
            l=patch_attention.to(B.dtype).T @ B
        else:
            # eq:genomic_leaf_interaction; duplicate gene leaves share the same B row.
            l=B[self.pi]
        # eq:adaptive_knowledge_injection
        leaf_u=self.LN_leaf(l+torch.sigmoid(self.W_l(torch.cat([l,k_leaf],-1)))*k_leaf)
        u={v:leaf_u[j] for j,v in enumerate(tree.leaves)}; alpha={}
        for level in range(tree.depth-1,0,-1):
            for v in (j for j,n in enumerate(tree.nodes) if n.level==level):
                children=tree.children[v]; ch=torch.stack([u[j] for j in children])
                # eq:hierarchical_semantic_attention, eq:bottom_up_semantic_aggregation
                if mode=='hierarchy': w=(self.W_b(ch) @ k[v]/math.sqrt(self.d_q)).float().softmax(dim=0)
                else: w=torch.full((len(children),),1/len(children),device=ch.device,dtype=torch.float32)
                alpha[v]=w; u[v]=self.LN_bottom(w.to(ch.dtype) @ ch)
        # eq:top_down_context_propagation. Flat variants ignore ancestors; static uses fixed averaging.
        u_hat={tree.root:u[tree.root]}
        for level in range(2,tree.depth):
            for v in (j for j,n in enumerate(tree.nodes) if n.level==level):
                if not top_down or mode in ('flat','name','template','single'): u_hat[v]=u[v]; continue
                parent=u_hat[tree.parent[v]]
                if mode=='static': u_hat[v]=self.LN_top((u[v]+parent)/2)
                else: u_hat[v]=self.LN_top(u[v]+torch.sigmoid(self.W_d(torch.cat([u[v],parent],-1)))*parent)
        # eq:knowledge_enhanced_representations
        H_tilde=torch.stack([u_hat[v] for v in tree.attrs]); details={}
        if explain:
            details['child_attention']=alpha
            if self.q=='p':
                details['attribute_patch_attention']=torch.stack([patch_attention[:,[tree.leaf_position[j] for j in tree.children[v]]] @ alpha[v] for v in tree.attrs])
            else: details['leaf_gene_indices']=self.pi
        return H_tilde,details
