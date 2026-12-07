from pathlib import Path
import yaml
import random
import numpy as np
import torch

COHORTS = ('KIRC', 'KIRP', 'LUAD', 'LUSC', 'BLCA')

def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if cfg['cohort'] not in COHORTS:
        raise ValueError('Unsupported TCGA cohort')
    return cfg

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def device_for(name):
    return torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if name == 'auto' else name)
