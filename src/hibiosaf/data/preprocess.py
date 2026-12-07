"""Frozen feature extraction. No weights or raw slides are bundled."""
import os
from pathlib import Path
import math
import numpy as np
import pandas as pd
import torch
import h5py
from PIL import Image
from .trees import AttributeTree
from ..config import device_for

def conch_model(cfg,device):
    from conch.open_clip_custom import create_model_from_pretrained
    kwargs={}; token=os.getenv('HF_TOKEN')
    if token:kwargs['hf_auth_token']=token
    model,preprocess=create_model_from_pretrained('conch_ViT-B-16',checkpoint_path=cfg['preprocess']['conch_checkpoint'],**kwargs)
    return model.to(device).eval().requires_grad_(False),preprocess

@torch.inference_mode()
def encode_texts(texts,cfg,device,backend,model_id=None):
    if backend=='conch':
        from conch.open_clip_custom import tokenize,get_tokenizer
        model,_=conch_model(cfg,device); tokenizer=get_tokenizer()
        def encode(batch):return model.encode_text(tokenize(texts=batch,tokenizer=tokenizer).to(device))
    elif backend in ('clip','plip'):
        from transformers import CLIPModel,CLIPTokenizer
        if not model_id:raise ValueError('Specify model_id for CLIP/PLIP')
        model=CLIPModel.from_pretrained(model_id).to(device).eval().requires_grad_(False);tokenizer=CLIPTokenizer.from_pretrained(model_id)
        def encode(batch):return model.get_text_features(**tokenizer(batch,padding=True,truncation=True,return_tensors='pt').to(device))
    elif backend=='hf':
        from transformers import AutoModel,AutoTokenizer
        model_id=model_id or cfg['preprocess']['pubmedbert_model'];model=AutoModel.from_pretrained(model_id).to(device).eval().requires_grad_(False);tokenizer=AutoTokenizer.from_pretrained(model_id)
        def encode(batch):
            tokens=tokenizer(batch,padding=True,truncation=True,max_length=512,return_tensors='pt').to(device); hidden=model(**tokens).last_hidden_state; mask=tokens.attention_mask.unsqueeze(-1)
            return (hidden*mask).sum(1)/mask.sum(1).clamp_min(1)
    else:raise ValueError(backend)
    x=torch.cat([encode(texts[i:i+64]).float().cpu() for i in range(0,len(texts),64)])
    return torch.nn.functional.normalize(x,dim=-1)

def encode_trees(cfg,modality='both',backend=None,model_id=None):
    root=Path(cfg['data_root']); c=cfg['cohort']; folder=root/c/cfg.get('prototype_dir','prototypes');folder.mkdir(parents=True,exist_ok=True);device=device_for(cfg['train']['device']);mode=cfg['model']['prompt_mode']
    for q in ('p','g') if modality=='both' else (modality,):
        kind='pat' if q=='p' else 'gat';tree=AttributeTree.read(root/cfg[f'{kind}_workbook'],c,q,cfg['allow_example_trees']);method=backend or ('conch' if q=='p' else 'hf')
        features=encode_texts(tree.texts(mode),cfg,device,method,model_id)
        if features.shape[1]!=cfg['model'][f'D_t_{q}']:raise ValueError(f'{kind}: actual text dimension {features.shape[1]}; configure D_t_{q}')
        torch.save(dict(features=features,node_ids=[n.node_id for n in tree.nodes],fingerprint=tree.fingerprint(),mode=mode,encoder=method,model_id=model_id or (cfg['preprocess']['conch_checkpoint'] if method=='conch' else cfg['preprocess']['pubmedbert_model'])),folder/f'{kind}_{mode}.pt')

def tissue_mask(slide):
    """Thumbnail saturation + intensity screening; tune/inspect on each cohort."""
    thumb=slide.get_thumbnail((2048,2048)).convert('RGB'); arr=np.asarray(thumb).astype(np.float32)/255
    mx=arr.max(-1);mn=arr.min(-1);sat=(mx-mn)/(mx+1e-6)
    return (sat>0.10)&(arr.mean(-1)<0.93)&(arr.mean(-1)>0.08)

def slide_tiles(slide,patch_size,target_mag,tissue_fraction,objective=None):
    import openslide
    W,H=slide.dimensions
    objective=float(objective or slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER,0))
    if not objective:raise ValueError('Missing objective power: specify objective_power in slides.csv')
    ratio=objective/target_mag;size=max(1,round(patch_size*ratio));level=slide.get_best_level_for_downsample(max(1,ratio));ds=slide.level_downsamples[level];read_size=max(1,round(size/ds));mask=tissue_mask(slide);mh,mw=mask.shape
    for y in range(0,H-size+1,size):
        for x in range(0,W-size+1,size):
            y0=int(y/H*mh); y1=max(y0+1,math.ceil((y+size)/H*mh)); x0=int(x/W*mw);x1=max(x0+1,math.ceil((x+size)/W*mw))
            if mask[y0:y1,x0:x1].mean()<tissue_fraction:continue
            rgba=slide.read_region((x,y),level,(read_size,read_size)); background=Image.new('RGBA',rgba.size,'white');background.alpha_composite(rgba)
            yield (x,y),size,background.convert('RGB').resize((patch_size,patch_size),Image.Resampling.BILINEAR)

@torch.inference_mode()
def extract_wsi(cfg):
    import openslide
    folder=Path(cfg['data_root'])/cfg['cohort']; slides=pd.read_csv(folder/'clinical/slides.csv',keep_default_na=False);pc=cfg['preprocess'];device=device_for(cfg['train']['device']);model,preprocess=conch_model(cfg,device)
    if slides.empty:raise ValueError('Populate clinical/slides.csv before extracting features')
    if slides.slide_id.duplicated().any():raise ValueError('Duplicate slide IDs')
    (folder/'features').mkdir(exist_ok=True)
    for row in slides.itertuples():
        output=folder/'features'/f'{row.slide_id}.h5'; tmp=output.with_suffix('.h5.tmp'); coords=[]; batch=[];count=0
        with openslide.OpenSlide(str(folder/row.wsi_file)) as slide,h5py.File(tmp,'w') as h:
            features=h.create_dataset('features',shape=(0,cfg['model']['D_p']),maxshape=(None,cfg['model']['D_p']),dtype='f4',chunks=True)
            positions=h.create_dataset('coords',shape=(0,2),maxshape=(None,2),dtype='i8',chunks=True)
            def flush():
                nonlocal count
                if not batch:return
                x=model.encode_image(torch.stack(batch).to(device),proj_contrast=False,normalize=False).float().cpu().numpy()
                if x.shape!=(len(batch),cfg['model']['D_p']):raise ValueError(f'CONCH returned {x.shape}; expected D_p={cfg["model"]["D_p"]}')
                features.resize(count+len(x),axis=0);positions.resize(count+len(x),axis=0);features[count:]=x;positions[count:]=coords;count+=len(x);batch.clear();coords.clear()
            for coord,size,img in slide_tiles(slide,pc['patch_size'],pc['magnification'],pc['tissue_fraction'],getattr(row,'objective_power',None)):
                coords.append(coord);batch.append(preprocess(img));h.attrs['patch_size_level0']=size
                if len(batch)>=pc['batch_size']:flush()
            flush()
            if count==0:raise ValueError(f'No tissue patches for {row.slide_id}')
            h.attrs['slide_id']=row.slide_id;h.attrs['level0_dimensions']=slide.dimensions;h.attrs['encoder']=pc['conch_checkpoint'];h.attrs['magnification']=pc['magnification'];h.attrs['patch_size']=pc['patch_size']
        tmp.replace(output);print(f'{row.slide_id}: {count} patches')
