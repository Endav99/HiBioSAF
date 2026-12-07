# HiBioSAF

**Hierarchical knowledge-guided semantic alignment and complementary fusion for multimodal cancer survival prediction**

PyTorch research implementation of HiBioSAF. Uses frozen CONCH image/text encoders and PubMedBERT, patient-level Gated ABMIL, gene-centric multi-omics encoding, PAT/GAT hierarchy, dynamic fine-grained semantic alignment, consensus-guided fusion and discrete-time survival prediction.

本项目以 2026-12-07 上传的论文 LaTeX 中 Methods 和 Experiments 为依据。五个 TCGA 队列（KIRC、KIRP、LUAD、LUSC、BLCA）的 WSI 目录为空。PAT/GAT 工作簿为小规模结构示例，未经专家审核，不能直接用于真实实验。项目不包含真实患者数据、预训练权重、论文表格中的占位结果或已训练 checkpoint。

## Repository layout

```text
HiBioSAF/
├── configs/default.yaml          # paper hyperparameters
├── datasets/
│   ├── attribute_trees/PAT.xlsx   # 5 cohort sheets, 3 levels
│   ├── attribute_trees/GAT.xlsx   # 5 cohort sheets, 4 levels
│   ├── KIRC/ ... BLCA/
│   │   ├── WSI/                  # empty
│   │   ├── features/             # empty, HDF5 CONCH bags
│   │   ├── omics/                # empty, gene-centric CSV
│   │   ├── clinical/             # patient and slide manifest headers
│   │   ├── annotations/          # GO/Reactome annotation headers
│   │   └── prototypes/           # empty, frozen text embeddings
│   └── templates/
├── src/hibiosaf/
│   ├── models/                   # encoders, knowledge, alignment, fusion, survival
│   ├── data/                     # tree validation, datasets, preprocessing, generation
│   ├── engine.py                 # CV, fit, inference and transfer
│   ├── metrics.py                # C-index and IPCW iAUC
│   ├── visualization.py         # Fig. 3–7
│   ├── config.py
│   └── cli.py
├── scripts/                      # annotation import, ablation, baseline evaluation, figures
├── experiments/                  # input examples for comparative plots
├── tests/                        # isolated CPU unit/integration tests
├── docs/                         # data schema, equations, experiments, implementation decisions
├── pyproject.toml
├── requirements.txt
└── requirements-preprocess.txt
```

## Quick start

Use Python 3.10–3.12 and install the PyTorch build matching your CUDA driver from https://pytorch.org/get-started/locally/. Run from the repository root. Linux/WSL2 is recommended for WSI preprocessing.

```bash
python -m venv .venv
# Linux / WSL2
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -q
hibiosaf --help
```

The CPU tests generate small random embeddings and artificial outcome records only in pytest temporary directories; the test results are not research metrics. See `docs/TEST_REPORT.md`.

### Frozen preprocessing

```bash
pip install -r requirements-preprocess.txt
pip install git+https://github.com/mahmoodlab/CONCH.git
```

Request access to the [CONCH model weights](https://huggingface.co/MahmoodLab/CONCH) and accept the provider's terms. Set `HF_TOKEN` as needed. The PubMedBERT checkpoint is configured in `configs/default.yaml`. The official [CONCH repository](https://github.com/mahmoodlab/CONCH) documents `encode_image` and the model loading interface. Verify compatible package versions in your environment. For OpenSlide on Linux, install its native library if the Python binary package is unavailable.

1. Fill the patient/slide manifests and real EXP/CNV/MUT files following [data format](docs/DATA.md).
2. Replace the example trees with reviewed cancer-specific PAT/GAT sheets (`review_status=approved`); ensure at least six pathological attributes for the full Top-K sweep. The script `build-trees` produces pending-review drafts, not approved knowledge.
3. Extract real WSI features and text prototypes:

```bash
hibiosaf --cohort BLCA extract-wsi
hibiosaf --cohort BLCA encode-trees
hibiosaf --cohort BLCA train --run-dir outputs/BLCA/full --explain
```

The same command supports `--cohort KIRC`, `KIRP`, `LUAD`, `LUSC`. By default all five folds run; add `--fold 0` for one fold. Do not use `--allow-example-trees` for final research experiments.

### Outputs

Each run records its configuration, exact patient IDs, fold checkpoints, epoch loss history, train and validation predictions, per-time AUC, fold metrics, mean/std and OOF CSV. With `--explain`, per-patient NPZ files include attribute representations, similarity matrices, gating weights, patch coordinates and derived attention scores. Checkpoints store the fold's normalization, time cut points, gene order and tree fingerprints. Models are independently trained for each experiment; real results are calculated rather than loaded from the manuscript.

- [DATA.md](docs/DATA.md): file contracts and data preprocessing
- [EQUATIONS.md](docs/EQUATIONS.md): 31 equation-label to code map
- [EXPERIMENTS.md](docs/EXPERIMENTS.md): training, ablations, transfer, visualization, external baselines
- [IMPLEMENTATION.md](docs/IMPLEMENTATION.md): unspecified details, limitations and validation requirements

## Scope and usage

All main HiBioSAF equations are implemented. External baselines are **not** relabeled approximations: their upstream implementations, pretrained encoders and real prediction files must be obtained separately. Experimental wrappers consume the same patient splits and calculate comparable metrics. Frozen preprocessing, API generation, GPU memory and actual TCGA performance require validation with authorized data and weights. For research use only; not clinically validated. Respect the original licenses and data-use terms of TCGA, CONCH and all external dependencies. No license is assigned to the author's new project without their approval.
