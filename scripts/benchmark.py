"""Downstream (pre-extracted) inference time and trainable parameters; optional FLOP counts."""
import argparse,time,json
import numpy as np
import torch
from hibiosaf.engine import restore
p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--patients',nargs='+',required=True);p.add_argument('--warmup',type=int,default=5);p.add_argument('--repeat',type=int,default=20);p.add_argument('--count-flops',action='store_true');a=p.parse_args();exp,model,transform,ck=restore(a.checkpoint);model.eval();lat=[];flops=[]
def sync():
    if exp.device.type=='cuda':torch.cuda.synchronize()
with torch.inference_mode():
    for pid in a.patients:
        i=exp.data.ids.index(pid);x=exp.data.bag(i).to(exp.device);g=transform.apply(exp.data.X[i]).to(exp.device)
        for _ in range(a.warmup):model(x,g)
        sync();t=time.perf_counter()
        for _ in range(a.repeat):model(x,g)
        sync();lat.append((time.perf_counter()-t)/a.repeat)
        if a.count_flops:
            activities=[torch.profiler.ProfilerActivity.CPU]
            if exp.device.type=='cuda':activities.append(torch.profiler.ProfilerActivity.CUDA)
            with torch.profiler.profile(activities=activities,with_flops=True) as prof:model(x,g);sync()
            flops.append(sum(e.flops or 0 for e in prof.key_averages()))
print(json.dumps({'device':str(exp.device),'num_patients':len(lat),'seconds_mean':float(np.mean(lat)),'trainable_params':sum(p.numel() for p in model.parameters() if p.requires_grad),'supported_operator_flops_mean':float(np.mean(flops)) if flops else None,'flops_note':'Optional torch.profiler estimate: only FLOPs of supported operators (e.g. matrix multiplication), not a complete network FLOP count. Frozen preprocessing excluded.'},indent=2))
