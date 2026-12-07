"""Fixed cohort-specific PAT/GAT topology; eq:pat_construction, eq:gat_construction."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import pandas as pd
import torch

CATEGORIES = ('Tumor Suppression','Oncogenesis','Protein Kinases','Cellular Differentiation Markers','Transcription Factors','Cytokines & Growth Factors')
COLUMNS = ('node_id','parent_id','level','name','text','gene_id','annotation_source','review_status')

@dataclass(frozen=True)
class Node:
    node_id: str
    parent_id: str
    level: int
    name: str
    text: str
    gene_id: str = ''
    annotation_source: str = ''
    review_status: str = ''

class AttributeTree:
    def __init__(self, nodes, modality, allow_examples=False):
        self.nodes = tuple(nodes); self.modality = modality
        self.depth = 3 if modality == 'p' else 4
        if modality not in ('p','g'): raise ValueError(modality)
        self.index = {v.node_id:i for i,v in enumerate(nodes)}
        if len(self.index)!=len(nodes) or any(not n.node_id or not n.text or not n.name for n in nodes):
            raise ValueError('Empty node fields or duplicate node IDs')
        roots = [i for i,n in enumerate(nodes) if n.level == 1]
        if len(roots)!=1: raise ValueError('Exactly one root required')
        self.root = roots[0]
        self.children = [[] for _ in nodes]
        self.parent = [-1]*len(nodes)
        for i,n in enumerate(nodes):
            if not 1<=n.level<=self.depth: raise ValueError('Invalid level')
            if i == self.root:
                if n.parent_id: raise ValueError('Root must have empty parent')
                continue
            if n.parent_id not in self.index: raise ValueError(f'Unknown parent: {n.parent_id}')
            p=self.index[n.parent_id]
            if nodes[p].level != n.level-1: raise ValueError('Edges must connect adjacent levels')
            self.parent[i]=p; self.children[p].append(i)
        self.leaves = [i for i,n in enumerate(nodes) if n.level==self.depth]
        for i,n in enumerate(nodes):
            if n.level<self.depth and not self.children[i]: raise ValueError(f'Empty branch: {n.node_id}')
            if modality=='g' and n.level==self.depth and (not n.gene_id or not n.annotation_source): raise ValueError('GAT leaf requires gene ID and annotation source')
        if modality=='g' and set(nodes[i].name for i in self.children[self.root])!=set(CATEGORIES): raise ValueError('GAT must have exactly six prescribed categories')
        if modality=='g' and len(self.children[self.root])!=6: raise ValueError('Duplicate GAT categories')
        if not allow_examples and any(n.review_status != 'approved' for n in nodes):
            raise ValueError('Tree is not expert-approved. For smoke tests only use allow_example_trees=true.')
        self.attrs = [i for i,n in enumerate(nodes) if n.level==self.depth-1]
        if modality=='g':
            self.attrs = [a for cat in self.children[self.root] for a in self.children[cat]]
        self.leaf_position={i:j for j,i in enumerate(self.leaves)}
        self.attr_position={i:j for j,i in enumerate(self.attrs)}
        self.gene_ids=sorted({nodes[i].gene_id for i in self.leaves}) if modality=='g' else []
    @classmethod
    def read(cls,path,sheet,modality,allow_examples=False):
        path=Path(path)
        df=pd.read_excel(path,sheet_name=sheet,dtype=str,keep_default_na=False) if path.suffix.lower()=='.xlsx' else pd.read_csv(path,dtype=str,keep_default_na=False)
        if not set(COLUMNS).issubset(df.columns): raise ValueError(f'Missing columns: {set(COLUMNS)-set(df.columns)}')
        nodes=[]
        for row in df.to_dict('records'):
            d={k:str(row[k]).strip() for k in COLUMNS}; d['level']=int(d['level']); nodes.append(Node(**d))
        return cls(nodes,modality,allow_examples)
    def fingerprint(self):
        return hashlib.sha256(json.dumps([n.__dict__ for n in self.nodes],sort_keys=True).encode()).hexdigest()
    def texts(self,mode='hierarchy'):
        if mode in ('hierarchy','static','flat'): return [n.text for n in self.nodes]
        if mode not in ('name','template','single'): raise ValueError(mode)
        texts=[n.text for n in self.nodes]
        # One canonical description for each pathology attribute or gene; repeated leaves share text.
        first={}
        for i in self.leaves:
            n=self.nodes[i]; key=self.parent[i] if self.modality=='p' else n.gene_id
            first.setdefault(key,n.text)
            name=self.nodes[self.parent[i]].name if self.modality=='p' else n.gene_id
            texts[i]=name if mode=='name' else (('A histopathological image showing '+name+'.') if self.modality=='p' else (name+' is a human gene.')) if mode=='template' else first[key]
        return texts
    def gene_indices(self,genes):
        lookup={g:i for i,g in enumerate(genes)}
        if len(lookup)!=len(genes): raise ValueError('Duplicate gene identifiers')
        try: return [lookup[self.nodes[i].gene_id] for i in self.leaves]
        except KeyError as e: raise ValueError(f'GAT leaf gene missing from numerical data: {e}') from e
    def category_indices(self):
        if self.modality!='g': raise ValueError('GAT only')
        cats=self.children[self.root]
        return [cats.index(self.parent[i]) for i in self.attrs]

def load_prototypes(path,tree,mode):
    obj=torch.load(path,map_location='cpu',weights_only=True)
    if obj['fingerprint']!=tree.fingerprint() or obj['mode']!=mode or obj['node_ids']!=[n.node_id for n in tree.nodes]: raise ValueError('Text cache does not match current tree/mode; regenerate it')
    x=obj['features'].float()
    if x.ndim!=2 or x.shape[0]!=len(tree.nodes) or not torch.isfinite(x).all() or (x.norm(dim=-1)<=0).any(): raise ValueError('Invalid prototype cache')
    return torch.nn.functional.normalize(x,dim=-1)
