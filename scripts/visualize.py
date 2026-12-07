"""Usage examples are in docs/EXPERIMENTS.md. All inputs are actual inference outputs."""
import argparse,json
from pathlib import Path
from hibiosaf.engine import Experiment
from hibiosaf.visualization import importance_heatmaps,associations,tsne_epochs,km_comparison,patient_case

p=argparse.ArgumentParser();sub=p.add_subparsers(dest='fig',required=True)
for name in ('importance','chord'):
    s=sub.add_parser(name);s.add_argument('--runs',nargs='+',required=True);s.add_argument('--out',required=True)
s=sub.add_parser('tsne');s.add_argument('--checkpoints',nargs='+',required=True);s.add_argument('--patients',nargs='+',required=True);s.add_argument('--out',required=True)
s=sub.add_parser('km');s.add_argument('--map',required=True);s.add_argument('--methods',nargs='+',default=['KPVG','MoHD','CGDF','HiBioSAF']);s.add_argument('--out',required=True)
s=sub.add_parser('case');s.add_argument('--run',required=True);s.add_argument('--npz',required=True);s.add_argument('--slide',required=True);s.add_argument('--slide-id',required=True);s.add_argument('--out',required=True)
a=p.parse_args();Path(a.out).parent.mkdir(parents=True,exist_ok=True)
if a.fig in ('importance','chord'):
    exps=[Experiment(json.loads((Path(r)/'config.json').read_text())) for r in a.runs];(importance_heatmaps if a.fig=='importance' else associations)(exps,a.runs,a.out)
elif a.fig=='tsne':tsne_epochs(a.checkpoints,a.patients,a.out)
elif a.fig=='km':
    m=json.loads(Path(a.map).read_text());km_comparison(m,a.methods,list(m),a.out)
else:patient_case(Experiment(json.loads((Path(a.run)/'config.json').read_text())),a.npz,a.slide,a.slide_id,a.out)
