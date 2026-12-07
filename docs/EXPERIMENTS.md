# 实验运行指南

以下命令均在仓库根目录执行。真实数据、经审核的树和冻结 embedding 必须先准备好。默认单患者迭代、累积 8、AdamW、50 epoch、五折，参数来自论文。所有路径均为示例命名。

## Table 2 主实验

```bash
hibiosaf --cohort KIRC train --run-dir outputs/KIRC/full --explain
hibiosaf --cohort KIRP train --run-dir outputs/KIRP/full --explain
hibiosaf --cohort LUAD train --run-dir outputs/LUAD/full --explain
hibiosaf --cohort LUSC train --run-dir outputs/LUSC/full --explain
hibiosaf --cohort BLCA train --run-dir outputs/BLCA/full --explain
```

`fold_metrics.csv` 给出 C-index/iAUC 的 0–1 数值；`summary.json` 记录 mean/std（论文表格百分比需乘 100）。如 iAUC 范围不适用，先在研究方案中确定共同可评估的随访区间再统一重跑所有方法，而不是为每个方法单独选择范围。禁止用模拟或参考论文曲线代替实验结果。

### 外部基线比较

表中 MLP、SNN、DeepSurv、SNNTrans、ABMIL、CLAM、TransMIL、MambaMIL（及英文正文 Patch-GCN），多模态 MCAT、MOTCat、CMTA、SurvPath、SurMoE、KPVG、MoHD、CGDF：使用各原始实现，在相同划分、数据和评价协议下训练。本文未提供这些外部方法的全部复现源码。可将 `fold_k/split.json` 交给外部训练程序；导出 `baseline_run/fold_k/train_predictions.csv` 和 `predictions.csv`，字段 `patient_id,time_months,event,risk`，风险高值代表高风险。

```bash
python scripts/compare_predictions.py --reference-run outputs/LUAD/full --baseline-run path/to/external_MCAT --outdir outputs/LUAD/MCAT
```

该脚本校验训练/测试患者一致性和临床标签后独立计算 C-index/iAUC 及训练中位数风险分组，生成 OOF CSV。它不执行外部训练，也不能验证外部代码是否真的按该 split 训练。不同 encoder、数据维度需在论文统一说明。

## Table 3 双向少样本跨癌种迁移

```bash
hibiosaf --cohort LUAD pretrain --run-dir outputs/source_LUAD
hibiosaf --cohort BLCA transfer --source-checkpoint outputs/source_LUAD/epoch_050.pt --run-dir outputs/LUAD_to_BLCA
hibiosaf --cohort BLCA transfer --scratch --run-dir outputs/BLCA_scratch
hibiosaf --cohort BLCA pretrain --run-dir outputs/source_BLCA
hibiosaf --cohort LUAD transfer --source-checkpoint outputs/source_BLCA/epoch_050.pt --run-dir outputs/BLCA_to_LUAD
hibiosaf --cohort LUAD transfer --scratch --run-dir outputs/LUAD_scratch
```

源域/目标域冻结编码器和树可用不同文本但相同 embedding 维度；target-specific GAT 按 ID 对齐。目标域归一化/生存区间/删失估计完全从当前少样本训练折计算。Scratch 与 transfer 使用相同抽样种子和患者划分。源域全量预训练 checkpoint 不用于同域五折评估。

## Table 4 效率

```bash
python scripts/benchmark.py --checkpoint outputs/BLCA/full/fold_0/epoch_050.pt --patients PATIENT_ID_1 PATIENT_ID_2 --warmup 5 --repeat 20 --count-flops
```

测量已提取特征的下游网络推理时间和可训练参数，不计冻结视觉/文本预处理。FLOPs 使用 profiler 支持的算子计数时只能解释为部分 FLOPs；应在统一患者、硬件、算子统计口径下比较。真实 GPU 实测待完成。

## Table 5 模块消融

```bash
python scripts/run_ablation.py --cohort BLCA --group modules --dry-run
python scripts/run_ablation.py --cohort BLCA --group modules
python scripts/run_ablation.py --cohort LUAD --group modules
```

| 论文表格 | CLI variant |
|---|---|
| Baseline | baseline |
| w/ P-HKI | add_p_hki |
| w/ G-HKI | add_g_hki |
| w/ BP | add_bp |
| w/ BP & Align | add_bp_align |
| w/o P-HKI | no_p_hki |
| w/o G-HKI | no_g_hki |
| w/o Top-down | no_top_down |
| w/o Alignment Loss | no_alignment_loss |
| w/o Context Preservation | no_context |
| w/o Norm Balancing | no_norm_balance |
| w/o Consensus Guidance | no_consensus |
| HiBioSAF | full |

例如单变体：`hibiosaf --cohort LUAD train --variant no_alignment_loss --run-dir outputs/LUAD/no_alignment_loss --explain`。

## Table 6 编码器

数值组学：`python scripts/run_ablation.py --cohort BLCA --group genomics`。其它视觉/文本编码器替换需分别生成对应的真实 HDF5/prototype cache，并使用独立配置指定 D_p、D_t_p、D_t_g；不可误用 CONCH 缓存。HF 文本模型统一 masked mean pooling（CLIP/PLIP 使用原模型 text embedding），例如：

```bash
# Copy default.yaml to configs/biobert.yaml, edit prototype_dir and D_t_p as needed.
hibiosaf --config configs/biobert.yaml --cohort BLCA encode-trees --modality p --backend hf --model-id dmis-lab/biobert-base-cased-v1.2 --text-dim 768
hibiosaf --config configs/biobert.yaml --cohort BLCA encode-trees --modality g
hibiosaf --config configs/biobert.yaml --cohort BLCA train --run-dir outputs/BLCA/pat_biobert
```

使用实际视觉模型提供者的特征抽取代码；统一写入本项目 HDF5 协议。替换的视觉模型列表见论文（KimiaNet、CLIP、CTransPath、PLIP、PathDino、UNI、Prov-GigaPath、CONCH）。这些外部提取器没有随包完整实现。

## Table 7 超参实验

```bash
python scripts/run_ablation.py --cohort BLCA --group hyperparameters
python scripts/run_ablation.py --cohort LUAD --group hyperparameters
```

每次只改一个参数：h=1/2/3/4/5，lambda=0/.05/.1/.2/.3/.5，tau_f=.01/.05/.1/.2/.3/.5。默认配置为 h=2, lambda=.1, tau_f=.1。必须满足 h < 病理属性数。也可使用 `--h`、`--lambda-align`、`--tau-f`。

## Table 8 文本提示

先为六种提示配置生成两个模态的文本 embedding：

```bash
hibiosaf --cohort BLCA encode-trees --prompt-mode name
hibiosaf --cohort BLCA encode-trees --prompt-mode template
hibiosaf --cohort BLCA encode-trees --prompt-mode single
hibiosaf --cohort BLCA encode-trees --prompt-mode flat
hibiosaf --cohort BLCA encode-trees --prompt-mode static
hibiosaf --cohort BLCA encode-trees --prompt-mode hierarchy
python scripts/run_ablation.py --cohort BLCA --group prompts
```

LUAD 同理。所有模式保持相同属性 token 数及下游架构。实现中 `single` 复用首条描述；严格论文实验可用独立 LLM 单描述替代，另存经审核的树与对应 cache。`static` 使用均值层级传播、`flat` 仅保留属性对应关系；详见 IMPLEMENTATION。

## Fig. 3–7：可视化

使用 `--explain` 运行最终模型并保存 OOF 解释数据，不从指标反推权重。

```bash
python scripts/visualize.py importance --runs outputs/LUAD/full outputs/BLCA/full --out outputs/fig3.png
python scripts/visualize.py chord --runs outputs/LUAD/full outputs/BLCA/full --out outputs/fig4.png
```

Fig.5：使用相同验证患者 ID 与 Epoch 1/25/50 checkpoint；对 `full`、`no_alignment_loss` 及两个队列分别调用，之后合并子图。每个 panel 联合两模态独立拟合 t-SNE，不比较绝对坐标。

```bash
python scripts/visualize.py tsne --checkpoints outputs/LUAD/full/fold_0/epoch_001.pt outputs/LUAD/full/fold_0/epoch_025.pt outputs/LUAD/full/fold_0/epoch_050.pt --patients PATIENT_ID_1 PATIENT_ID_2 --out outputs/fig5_LUAD_full.png
```

Fig.6：先运行外部 KPVG/MoHD/CGDF 真实训练，导入相同五折预测结果。配置 `experiments/km_map.example.json` 路径后：

```bash
python scripts/visualize.py km --map experiments/km_map.example.json --out outputs/fig6.png
```

Fig.7：根据真实 OOF 风险分组与实际随访选择两个 BLCA 病例，分别使用匹配的 NPZ、slide_id 和原 WSI 输出。每个病例的可视化包括真实 WSI、注意力叠加、ROI、派生基因重要性及语义矩阵；可将两个单病例 panel 横向排版。不能从病理图像主观判断生存月数或补造模型权重。

```bash
python scripts/visualize.py case --run outputs/BLCA/full --npz outputs/BLCA/full/fold_0/representations/00000.npz --slide datasets/BLCA/WSI/SLIDE_ID.svs --slide-id SLIDE_ID --out outputs/fig7_case.png
```

## 推理

```bash
hibiosaf predict --checkpoint outputs/BLCA/full/fold_0/epoch_050.pt --patients PATIENT_ID_1 --outdir outputs/prediction --explain
```

默认加载 checkpoint 保存的配置；若换机器，请保持数据根目录可达，修改配置路径或使用同目录结构。本实现针对有真实临床 manifest 的科研评估，未提供无标签临床部署服务。
