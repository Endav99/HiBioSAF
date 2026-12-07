"""Patient-level matched bags and gene-wise numerical measurements."""
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedKFold

OMICS=['EXP','CNV','MUT']

class CohortData:
    def __init__(self,folder,genes,D_p):
        self.folder=Path(folder); self.genes=list(genes); self.D_p=D_p
        path=self.folder/'clinical/patients.csv'
        df=pd.read_csv(path,dtype={'patient_id':str,'feature_files':str,'omics_file':str},keep_default_na=False)
        required={'patient_id','time_months','event','feature_files','omics_file'}
        if not required.issubset(df): raise ValueError(f'Missing columns: {required-set(df)}')
        if df.empty: raise ValueError(f'{path} is empty; populate with paired patient records first')
        if df.patient_id.duplicated().any() or (df.patient_id=='').any(): raise ValueError('One nonempty unique row per patient required')
        self.df=df.sort_values('patient_id').reset_index(drop=True)
        self.ids=self.df.patient_id.tolist(); self.times=pd.to_numeric(self.df.time_months).to_numpy(float); events=pd.to_numeric(self.df.event).to_numpy(float)
        if not np.isfinite(self.times).all() or (self.times<=0).any() or not np.isin(events,[0,1]).all(): raise ValueError('Invalid survival labels')
        self.events=events.astype(int)
        self.features=[]; omics=[]; owners={}
        for row in self.df.itertuples():
            files=[self.folder/x.strip() for x in row.feature_files.split(';') if x.strip()]
            if not files: raise ValueError(f'No WSI features for {row.patient_id}')
            for f in files:
                if not f.is_file(): raise FileNotFoundError(f)
                if f.resolve() in owners: raise ValueError(f'Feature file repeated across manifest: {f}')
                owners[f.resolve()]=row.patient_id
            self.features.append(files)
            g=pd.read_csv(self.folder/row.omics_file,dtype={'gene_id':str}).set_index('gene_id')
            if not g.index.is_unique: raise ValueError('Duplicate gene IDs in omics file')
            # Explicit missing values are rejected, never silently imputed as no mutation.
            x=g.reindex(self.genes)[OMICS].to_numpy(np.float32)
            if not np.isfinite(x).all() or not np.isin(x[:,2],[0,1]).all(): raise ValueError(f'Missing/invalid omics for {row.patient_id}')
            omics.append(x)
        self.X=np.stack(omics)
    def folds(self,k,seed):
        if np.bincount(self.events,minlength=2).min()<k: raise ValueError('Insufficient patients in an event stratum for requested folds')
        return list(StratifiedKFold(k,shuffle=True,random_state=seed).split(self.ids,self.events))
    def bag(self,i,with_coords=False):
        parts=[]; coords=[]; slide_ids=[]; patch_sizes=[]
        for f in self.features[i]:
            with h5py.File(f,'r') as h:
                x=h['features'][:].astype(np.float32)
                if x.ndim!=2 or x.shape[1]!=self.D_p or len(x)==0 or not np.isfinite(x).all(): raise ValueError(f'Bad patch features: {f}')
                parts.append(x)
                if with_coords:
                    c=h['coords'][:].astype(np.int64) if 'coords' in h else np.full((len(x),2),-1,dtype=np.int64)
                    if c.shape!=(len(x),2): raise ValueError('Invalid coordinates')
                    coords.append(c); slide_ids.extend([str(h.attrs.get('slide_id',f.stem))]*len(x)); patch_sizes.extend([int(h.attrs.get('patch_size_level0',0))]*len(x))
        H=torch.from_numpy(np.concatenate(parts))
        return (H,np.concatenate(coords),np.asarray(slide_ids),np.asarray(patch_sizes)) if with_coords else H

class FoldTransform:
    def __init__(self,mean,std,cuts):self.mean=np.asarray(mean,np.float32);self.std=np.asarray(std,np.float32);self.cuts=np.asarray(cuts,float)
    @classmethod
    def fit(cls,data,train,K):
        X=data.X[train,:,:2]; mean=X.mean(0); std=X.std(0); std=np.where(std<1e-8,1.,std)
        uncensored=data.times[train][data.events[train]==1]
        if len(uncensored)<K: raise ValueError('Too few training events to estimate survival time quantiles')
        cuts=np.quantile(uncensored,np.arange(1,K)/K)
        if np.any(np.diff(cuts)<=0): raise ValueError('Tied survival quantiles; four distinct intervals unavailable')
        return cls(mean,std,cuts)
    def apply(self,x):
        x=x.copy();x[:,:2]=(x[:,:2]-self.mean)/self.std;return torch.from_numpy(x)
    def interval(self,t):return int(np.searchsorted(self.cuts,t,side='left'))
    def state(self):return {'mean':self.mean.tolist(),'std':self.std.tolist(),'cuts':self.cuts.tolist()}

class PatientDataset(Dataset):
    def __init__(self,data,indices,transform):self.data=data;self.indices=np.asarray(indices);self.transform=transform
    def __len__(self):return len(self.indices)
    def __getitem__(self,j):
        i=int(self.indices[j]); d=self.data
        return dict(patient_id=d.ids[i],H_p=d.bag(i),X_g=self.transform.apply(d.X[i]),y=self.transform.interval(d.times[i]),delta=int(d.events[i]),time=float(d.times[i]),index=i)

def few_shot_indices(data,indices,fraction,seed):
    rng=np.random.default_rng(seed); chosen=[]
    for event in (0,1):
        members=np.asarray(indices)[data.events[indices]==event]; n=max(1,round(len(members)*fraction))
        chosen.extend(rng.choice(members,n,replace=False).tolist())
    return np.asarray(sorted(chosen))
