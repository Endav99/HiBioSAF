"""Evaluate external baselines with exactly the same held-out patient IDs and training splits.
Each method exports fold-specific train_predictions.csv and predictions.csv.
No surrogate is labeled as an external published method.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from hibiosaf.metrics import concordance,integrated_auc
p=argparse.ArgumentParser();p.add_argument('--reference-run',required=True);p.add_argument('--baseline-run',required=True);p.add_argument('--outdir',required=True);a=p.parse_args();ref=Path(a.reference_run);base=Path(a.baseline_run);out=Path(a.outdir);out.mkdir(parents=True,exist_ok=True);cfg=json.loads((ref/'config.json').read_text());splits=json.loads((ref/'splits.json').read_text());mc=cfg['metrics'];grid=np.linspace(mc['auc_start'],mc['auc_end'],mc['auc_points']);rows=[];preds=[]
for split in splits:
    k=split['fold'];tr=pd.read_csv(base/f'fold_{k}/train_predictions.csv');te=pd.read_csv(base/f'fold_{k}/predictions.csv');rr=pd.read_csv(ref/f'fold_{k}/predictions.csv')
    for df,ids in [(tr,split['train']),(te,split['test'])]:
        if not {'patient_id','time_months','event','risk'}.issubset(df) or df.patient_id.duplicated().any() or set(df.patient_id)!=set(ids):raise ValueError(f'Wrong fold membership: {k}')
        if not np.isfinite(df[['time_months','event','risk']].to_numpy(float)).all() or not df.event.isin([0,1]).all() or not (df.time_months>0).all():raise ValueError('Invalid baseline data')
    expected=rr.set_index('patient_id')[['time_months','event']].sort_index();actual=te.set_index('patient_id')[['time_months','event']].sort_index()
    if not np.allclose(expected.to_numpy(),actual.to_numpy()):raise ValueError('Held-out outcome mismatch')
    # Check training labels against the clinical table too (necessary for censor weights).
    clinical=pd.read_csv(Path(cfg['data_root'])/cfg['cohort']/'clinical/patients.csv').set_index('patient_id');actual=tr.set_index('patient_id')[['time_months','event']].sort_index();expected=clinical.loc[actual.index,['time_months','event']]
    if not np.allclose(actual.to_numpy(),expected.to_numpy()):raise ValueError('Training outcome mismatch')
    te['fold']=k;te['train_median']=tr.risk.median();te['risk_group']=np.where(te.risk>te.train_median,'High Risk','Low Risk');te['risk_percentile']=np.searchsorted(np.sort(tr.risk.to_numpy()),te.risk,side='right')/len(tr);preds.append(te)
    iauc,_=integrated_auc(tr.time_months,tr.event,te.time_months,te.event,te.risk,grid);rows.append({'fold':k,'c_index':concordance(te.time_months,te.event,te.risk),'iAUC':iauc})
metrics=pd.DataFrame(rows);metrics.to_csv(out/'fold_metrics.csv',index=False);pd.concat(preds,ignore_index=True).to_csv(out/'oof_predictions.csv',index=False)
print(metrics.to_string(index=False));print(metrics[['c_index','iAUC']].agg(['mean','std']).to_string())
