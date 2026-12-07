"""Figures 3–7 from actual saved predictions/representations, never table-derived fabricated results."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colors,cm
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch,Rectangle
from sklearn.manifold import TSNE
from .data.trees import CATEGORIES

BLUE='#4C94C3';ORANGE='#E79040'

def save(fig,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=400,bbox_inches='tight');plt.close(fig)

def read_explanations(run_dir):
    path=Path(run_dir);pred=pd.read_csv(path/'oof_predictions.csv'); records={}
    if pred.patient_id.duplicated().any():raise ValueError('OOF must have one row per patient')
    for file in path.glob('fold_*/representations/*.npz'):
        with np.load(file,allow_pickle=False) as d:
            pid=str(d['patient_id']);
            if pid in records:raise ValueError('Duplicate patient explanations')
            records[pid]={k:d[k] for k in d.files}
    if set(records)!=set(pred.patient_id):raise ValueError('Missing OOF explanations. Train with --explain.')
    return pred,records

def genomic_groups(values,gat):
    cats=np.asarray(gat.category_indices());return np.stack([values[cats==k].mean(axis=0) for k in range(6)])

def attr_names(tree):return [tree.nodes[i].name for i in tree.attrs]

def minmax_rows(x):
    x=np.asarray(x);lo=x.min(1,keepdims=True);hi=x.max(1,keepdims=True);return np.divide(x-lo,hi-lo,out=np.zeros_like(x),where=(hi-lo)>1e-12)

def importance_heatmaps(exps,run_dirs,out):
    """Fig.3: columns are held-out patients; same ordering for both modalities."""
    fig,axes=plt.subplots(2*len(exps),1,figsize=(10,3.7*len(exps)),squeeze=False)
    for k,(exp,run) in enumerate(zip(exps,run_dirs)):
        pred,records=read_explanations(run);pred=pred.assign(group_order=(pred.risk_group=='High Risk').astype(int)).sort_values(['group_order','risk_percentile']);ids=pred.patient_id
        P=minmax_rows(np.stack([records[i]['omega_p'] for i in ids]));G=minmax_rows(np.stack([genomic_groups(records[i]['omega_g'],exp.gat) for i in ids]));nlow=(pred.risk_group=='Low Risk').sum()
        for j,(x,labels,cmap) in enumerate([(P,attr_names(exp.pat),'viridis'),(G,CATEGORIES,'plasma')]):
            ax=axes[k*2+j,0];im=ax.imshow(x.T,aspect='auto',interpolation='nearest',cmap=cmap,vmin=0,vmax=1);ax.set_yticks(range(len(labels)),labels=labels,fontsize=8);ax.set_xticks([]);ax.axvline(nlow-.5,color='white',lw=1);fig.colorbar(im,ax=ax,pad=.02,fraction=.025)
            if j==0:ax.set_title(f'TCGA-{exp.cohort} | Low risk / High risk')
        axes[k*2+1,0].set_xlabel('Patients ordered by within-fold risk percentile')
    fig.tight_layout();save(fig,out)

def chord(ax,assoc,p_names,g_names,threshold=.5):
    # Shared similarity scale: (cosine+1)/2, threshold fixed across risk groups.
    m,n=assoc.shape;pa=np.linspace(np.pi/2+.12,3*np.pi/2-.12,n);ga=np.linspace(-np.pi/2+.12,np.pi/2-.12,m)
    P=np.c_[np.cos(pa),np.sin(pa)];G=np.c_[np.cos(ga),np.sin(ga)]
    for i in range(m):
        for j in range(n):
            v=(assoc[i,j]+1)/2
            if v<threshold:continue
            pp=P[j];gg=G[i];path=MplPath([pp,pp*.25,gg*.25,gg],[MplPath.MOVETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4]);ax.add_patch(PathPatch(path,facecolor='none',edgecolor=plt.cm.viridis(v),lw=.3+2.2*v,alpha=.5))
    for points,names,color in ((P,p_names,ORANGE),(G,g_names,BLUE)):
        ax.scatter(points[:,0],points[:,1],color=color,s=25,zorder=3)
        for (x,y),label in zip(points,names):ax.text(x*1.12,y*1.12,label,fontsize=7,ha='right' if x<0 else 'left',va='center')
    ax.set(xlim=(-1.8,1.8),ylim=(-1.25,1.25),aspect='equal');ax.axis('off')

def associations(exps,run_dirs,out,threshold=.5):
    """Fig.4: cohort-level mean S, not causal molecular interactions."""
    fig,axes=plt.subplots(len(exps),2,figsize=(12,4.5*len(exps)),squeeze=False)
    for k,(exp,run) in enumerate(zip(exps,run_dirs)):
        pred,records=read_explanations(run)
        for j,group in enumerate(('Low Risk','High Risk')):
            ids=pred.loc[pred.risk_group==group,'patient_id']
            if len(ids)==0:raise ValueError(f'No {group} patients')
            assoc=np.mean([genomic_groups(records[i]['S'],exp.gat) for i in ids],axis=0);ax=axes[k,j]
            chord(ax,assoc,[f'P{i+1}' for i in range(len(exp.pat.attrs))],[f'G{i+1}' for i in range(6)],threshold);ax.set_title(f'{exp.cohort} | {group}')
        # Actual label mapping stored in an adjacent CSV, not ambiguous node IDs.
        pd.DataFrame([('pathology',f'P{i+1}',s) for i,s in enumerate(attr_names(exp.pat))]+[('genomics',f'G{i+1}',s) for i,s in enumerate(CATEGORIES)],columns=['modality','node','name']).to_csv(Path(out).with_name(f'{exp.cohort}_chord_labels.csv'),index=False)
    fig.colorbar(cm.ScalarMappable(norm=colors.Normalize(0,1),cmap='viridis'),ax=axes.ravel().tolist(),fraction=.02,label='Semantic association score');save(fig,out)

def tsne_epochs(checkpoints,patient_ids,out,seed=42,max_per_modality=1500):
    """Fig.5: joint t-SNE of pathology/genomics within each independently fitted panel."""
    import torch
    from .engine import restore
    fig,axes=plt.subplots(1,len(checkpoints),figsize=(4*len(checkpoints),3.8),squeeze=False)
    for ax,ckpath in zip(axes[0],checkpoints):
        exp,model,transform,ck=restore(ckpath);model.eval();p=[];g=[]
        if set(patient_ids)&set(ck['train_ids']):raise ValueError('Use held-out patients only')
        with torch.inference_mode():
            for pid in patient_ids:
                i=exp.data.ids.index(pid);out=model(exp.data.bag(i).to(exp.device),transform.apply(exp.data.X[i]).to(exp.device));p.append(out['A_p'].cpu().numpy());g.append(out['A_g'].cpu().numpy())
        p=np.concatenate(p);g=np.concatenate(g);n=min(len(p),len(g),max_per_modality);rng=np.random.default_rng(seed);x=np.concatenate([p[rng.choice(len(p),n,False)],g[rng.choice(len(g),n,False)]])
        if n<2:raise ValueError('Too few attribute vectors')
        z=TSNE(n_components=2,perplexity=min(30.,len(x)-1.),init='pca',learning_rate='auto',random_state=seed).fit_transform(x)
        ax.scatter(*z[:n].T,s=4,alpha=.55,color=BLUE,label='Pathology');ax.scatter(*z[n:].T,s=4,alpha=.55,color=ORANGE,label='Genomics');ax.set_title(f'{exp.cohort} | {exp.cfg["model"]["variant"]}\nEpoch {ck["epoch"]}');ax.set_xticks([]);ax.set_yticks([])
    axes[0,0].legend(frameon=False);fig.tight_layout();save(fig,out)

def km_comparison(run_map,methods,cohorts,out):
    """Fig.6: actual per-patient OOF predictions for each method, never digitized curves."""
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test
    fig,axes=plt.subplots(len(methods),len(cohorts),figsize=(3.05*len(cohorts),2.5*len(methods)),squeeze=False)
    for c,cohort in enumerate(cohorts):
        reference=None; xmax=0
        for method in methods:
            df=pd.read_csv(run_map[cohort][method]);required={'patient_id','time_months','event','risk_group'}
            if not required.issubset(df) or df.patient_id.duplicated().any():raise ValueError('Invalid OOF prediction CSV')
            base=df.set_index('patient_id')[['time_months','event']].sort_index()
            if reference is not None and not base.equals(reference):raise ValueError(f'Inconsistent patient labels across {cohort} methods')
            reference=base;xmax=max(xmax,df.time_months.max())
        for r,method in enumerate(methods):
            df=pd.read_csv(run_map[cohort][method]);ax=axes[r,c]
            low=df[df.risk_group=='Low Risk'];high=df[df.risk_group=='High Risk']
            if len(low)+len(high)!=len(df) or min(len(low),len(high))==0:raise ValueError('Invalid risk groups')
            for group,color,label in [(low,BLUE,'Low Risk'),(high,ORANGE,'High Risk')]:
                KaplanMeierFitter().fit(group.time_months,group.event,label=label).plot_survival_function(ax=ax,ci_show=True,ci_alpha=.22,show_censors=True,color=color,censor_styles={'marker':'+','ms':3},linewidth=1.2)
            p=logrank_test(low.time_months,high.time_months,event_observed_A=low.event,event_observed_B=high.event).p_value
            ax.text(.5,1.02,f'p-value = {p:.2e}',ha='center',transform=ax.transAxes,fontsize=8);ax.set_xlim(0,xmax*1.02);ax.set_ylim(0,1.03);ax.set_xlabel('Time (months)',fontsize=8);ax.set_ylabel('Survival probability' if c==0 else '',fontsize=8);ax.tick_params(labelsize=7);ax.legend(loc='upper right',fontsize=7)
            if r==0:ax.annotate(f'TCGA-{cohort}',(.5,1.17),xycoords='axes fraction',ha='center',fontsize=11,fontweight='bold')
            if c==0:ax.annotate(method,(-.35,.5),xycoords='axes fraction',rotation=90,ha='center',va='center',fontsize=10,fontweight='bold')
    fig.subplots_adjust(left=.09,right=.99,top=.93,bottom=.06,wspace=.35,hspace=.55);save(fig,out)

def patient_case(exp,npz_path,slide_path,slide_id,out,top_genes=10):
    """Fig.7: map actual patch attention to slide and extract non-overlapping observed ROIs."""
    import openslide
    d=np.load(npz_path,allow_pickle=False);mask=d['slide_ids']==slide_id;coords=d['coords'][mask];sizes=d['patch_sizes'][mask];w=d['patch_attention'][mask];pid=str(d['patient_id'])
    if not len(coords) or (coords<0).any() or (sizes<=0).any():raise ValueError('Missing level-0 patch coordinates/size')
    with openslide.OpenSlide(str(slide_path)) as slide:
        thumb=slide.get_thumbnail((1200,1200)).convert('RGB');W,H=slide.dimensions;tw,th=thumb.size;canvas=np.full((th,tw),np.nan)
        normalized=(w-w.min())/(max(w.max()-w.min(),1e-12))
        for (x,y),s,v in zip(coords,sizes,normalized):canvas[int(y/H*th):max(int(y/H*th)+1,int((y+s)/H*th)),int(x/W*tw):max(int(x/W*tw)+1,int((x+s)/W*tw))]=v
        fig=plt.figure(figsize=(12,7));gs=fig.add_gridspec(2,4);ax0=fig.add_subplot(gs[0,0]);ax1=fig.add_subplot(gs[0,1]);ax0.imshow(thumb);ax1.imshow(thumb);im=ax1.imshow(canvas,cmap='jet',alpha=np.where(np.isfinite(canvas),.55,0),vmin=0,vmax=1);fig.colorbar(im,ax=ax1,fraction=.045);ax0.set_title('Whole slide image');ax1.set_title('Patch attention')
        order=np.argsort(w)[::-1][:4];roi_gs=gs[0,2:].subgridspec(2,2)
        for j,i in enumerate(order):
            x,y=coords[i];s=int(sizes[i]);patch=slide.read_region((int(x),int(y)),0,(s,s)).convert('RGB').resize((256,256));a=fig.add_subplot(roi_gs[j//2,j%2]);a.imshow(patch);a.set_title(f'ROI {j+1}',fontsize=8);a.axis('off');ax0.add_patch(Rectangle((x/W*tw,y/H*th),s/W*tw,s/H*th,fill=False,edgecolor='red',lw=1))
        ax0.axis('off');ax1.axis('off');ax=fig.add_subplot(gs[1,:2]);gene=d['gene_attention'];inds=np.argsort(gene)[-top_genes:];ax.barh([exp.genes[i] for i in inds],gene[inds],color=BLUE);ax.set_xlabel('Derived gene importance');ax2=fig.add_subplot(gs[1,2:]);s=genomic_groups(d['S'],exp.gat);im=ax2.imshow(s.T,cmap='viridis',aspect='auto',vmin=-1,vmax=1);ax2.set_xticks(range(6),labels=[f'G{i+1}' for i in range(6)]);ax2.set_yticks(range(len(exp.pat.attrs)),labels=attr_names(exp.pat),fontsize=7);fig.colorbar(im,ax=ax2,fraction=.045,label='Cosine similarity');row=exp.data.ids.index(pid);fig.suptitle(f'{exp.cohort} | {pid} | observed follow-up: {exp.data.times[row]:.1f} months | event: {exp.data.events[row]}');fig.tight_layout();save(fig,out)
