"""Harrell C-index and cumulative/dynamic IPCW iAUC with training-fold censor KM."""
import numpy as np

def concordance(time,event,risk):
    time,event,risk=map(np.asarray,(time,event,risk))
    # Equal-time event/censor pairs are comparable, event/event ties are not.
    eligible=(event[:,None]==1)&((time[:,None]<time[None,:])|((time[:,None]==time[None,:])&(event[None,:]==0)))
    diff=risk[:,None]-risk[None,:]
    n=eligible.sum()
    return float(((diff>1e-8)[eligible].sum()+.5*(np.abs(diff[eligible])<=1e-8).sum())/n) if n else float('nan')

class CensorKM:
    def __init__(self,time,event):
        time,event=map(np.asarray,(time,event)); self.t=np.unique(time); s=1.; vals=[]
        for t in self.t:
            # Reverse KM: observed failures at a tied time leave before censoring events.
            at=(time>=t).sum()-((time==t)&(event==1)).sum(); cens=((time==t)&(event==0)).sum()
            if at:s*=1-cens/at
            vals.append(s)
        self.s=np.asarray(vals)
    def __call__(self,t,left=True):
        t=np.asarray(t); idx=np.searchsorted(self.t,t,side='left' if left else 'right')-1
        return np.where(idx<0,1.,self.s[np.maximum(idx,0)])

def integrated_auc(train_time,train_event,time,event,risk,grid):
    """Trapezoidal uniform-time integral of cumulative/dynamic IPCW AUC.
    Restrict to pre-specified horizons supported by both folds; return NaN if any grid point invalid.
    No extrapolation or silently shifting the horizon using held-out labels.
    """
    time,event,risk,grid=map(np.asarray,(time,event,risk,grid)); km=CensorKM(train_time,train_event)
    if len(grid)<2 or grid[-1]>=np.max(train_time) or grid[-1]>=np.max(time): return float('nan'),np.full(len(grid),np.nan)
    auc=[]
    for t in grid:
        cases=(time<=t)&(event==1); controls=time>t; g=km(time[cases],left=True)
        if not cases.any() or not controls.any() or (g<=1e-8).any() or km(t,left=False)<=1e-8:
            auc.append(np.nan);continue
        diff=risk[cases,None]-risk[None,controls]; w=1/g
        pairs=(diff>1e-8)+.5*(np.abs(diff)<=1e-8)
        auc.append(float((pairs*w[:,None]).sum()/(w.sum()*controls.sum())))
    auc=np.asarray(auc)
    if not np.isfinite(auc).all():return float('nan'),auc
    integ=np.trapezoid if hasattr(np,'trapezoid') else np.trapz
    return float(integ(auc,grid)/(grid[-1]-grid[0])),auc
