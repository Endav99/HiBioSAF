# 数据接入规范

## 1. 固定目录与空数据

五个队列均使用 `datasets/<cohort>/`。`WSI/` 只含 Git 空目录占位文件 `.gitkeep`，无真实玻片或图块；删除占位文件不影响训练。`clinical/patients.csv` 与 `slides.csv` 只提供表头。数据量由实际配对患者决定，不使用论文 Table 1 数字自动生成记录。真实数据下载需使用合法授权的 GDC/TCGA 资源。

- GDC: https://portal.gdc.cancer.gov/
- GDC data transfer: https://gdc.cancer.gov/access-data/gdc-data-transfer-tool
- HGNC: https://www.genenames.org/download/
- GO: https://geneontology.org/docs/download-go-annotations/
- Reactome: https://reactome.org/download-data

## 2. 数据文件约定

`clinical/slides.csv`: `slide_id,patient_id,wsi_file,objective_power`。每张 WSI 一行；`wsi_file` 是相对于 cohort 目录的路径，如 `WSI/slide_id.svs`。objective_power 可为空（从 OpenSlide 读取）；若元数据也缺失，显式填写真实扫描倍率。

`clinical/patients.csv`: `patient_id,time_months,event,feature_files,omics_file`。每位患者一行，`event=1` 表示事件发生（死亡），`event=0` 表示右删失；统一使用 OS（月），不得混用生存终点。多张 WSI 的 HDF5 路径用分号分隔，按给定顺序拼接 bag；同一 WSI 文件不能重复或跨患者共享。特征和组学路径均相对于当前队列目录。

```csv
patient_id,time_months,event,feature_files,omics_file
```

`features/<slide_id>.h5`: `features` 浮点矩阵 `[N_p,D_p]`，`coords` 整数矩阵 `[N_p,2]`（level-0 x,y）；属性 `slide_id`,`patch_size_level0`,`level0_dimensions`,`encoder`。默认 CONCH MIL embedding 512 维（不使用对比投影）。可接入预提取真实 embedding；不同视觉编码器实验时更换 HDF5 manifest 与 D_p，不混用编码器。

`omics/<patient_id>.csv`: `gene_id,EXP,CNV,MUT`，一行一个标准化基因标识。EXP 是表达数据（已按既定统一流程提取的数值），CNV 为统一编码的数值，MUT 为 0/1。使用统一基因 ID（示例使用 HGNC gene symbol）；GAT 叶节点可以复用同一 ID，不重复数值 token。实际基因顺序由 GAT 去重后排序确定；不在 GAT 的额外基因不参与模型。严格拒绝缺失和非法数值，而非把未测量的突变静默当作 0。训练折内对 EXP、CNV 进行逐基因 z-score；MUT 保留二值。标准差为 0 时除数置为 1。任何上游跨患者表达变换也必须避免泄漏。

## 3. PAT 和 GAT Excel

`datasets/attribute_trees/PAT.xlsx` 和 `GAT.xlsx` 各含 KIRC、KIRP、LUAD、LUSC、BLCA 五个 sheet；表头完全一致。当前为人工编写的结构样例（PAT 每队列 6 个病理属性、每个 2 个描述；GAT 每队列 6 个功能类别、12 个分子属性、25 个唯一基因、26 个描述，PTEN 在两个功能分支共享身份）。GAT 的示例基因集合在五个队列相同，仅用于演示，真实研究需根据各癌种重建。`review_status=example`；不能假装已专家审核。不要直接把 example 批量改成 approved，应实际审核、修订或移除后再标记。

| 字段 | 含义 |
|---|---|
| node_id | 当前树唯一节点编号，例如 r、a1、b1_1、d1_1_1 |
| parent_id | 直接父节点编号，根节点为空 |
| level | PAT 1–3，GAT 1–4 |
| name | 节点名称 |
| text | 实际送入文本编码器的描述 |
| gene_id | GAT 叶节点对应标准基因 ID，其余空 |
| annotation_source | GAT 叶节点实际 GO/Reactome 注释来源（示例字段待核实） |
| review_status | example / pending / approved |

PAT：诊断概念 r → 病理属性 a → 形态学描述 d。GAT：癌种概念 r → 六功能类别 a → 分子属性 b → 基因特异描述 d。每个非叶节点必须有子节点；所有边只连接相邻层级。训练默认拒绝非 approved 树，缓存哈希确保拓扑/文本变更后重新编码。真实树可以扩展，不要求示例节点数。

## 4. 离线构建真实知识树

先准备 `candidates.csv`（`gene_id,category`），类别为 GAT 表格中的六个英文名称。下载 HGNC complete set TSV、GO 人类 GAF 和 go-basic.obo、Reactome Ensembl2Reactome_All_Levels.txt。示例：

```bash
python scripts/prepare_annotations.py --candidates candidates.csv --hgnc hgnc_complete_set.txt --go-gaf goa_human.gaf.gz --go-obo go-basic.obo --reactome Ensembl2Reactome_All_Levels.txt --out datasets/BLCA/annotations/gene_annotations.csv
```

脚本标准化可唯一匹配的 HGNC 别名，提取 GO ID/名称/证据码及 Reactome 通路，拒绝无法匹配的基因。保留原始来源版本、下载日期和校验值。功能类别分配是独立知识整理步骤，需要研究者确认。生成树使用 `OPENAI_API_KEY` 环境变量，不传患者信息：

```bash
hibiosaf --cohort BLCA build-trees --diagnosis "Bladder urothelial carcinoma" --annotations datasets/BLCA/annotations/gene_annotations.csv --outdir datasets/BLCA/annotations/drafts --model-id YOUR_API_MODEL_ID
```

论文指定 GPT-6.2 API，但实际可用模型标识和权限需要账号确认；因此脚本要求显式传入真实模型 ID，不虚构 API 名称。逐层调用、JSON 输出、重复校验、基因覆盖检查及重试；API 成本与调用规模相关。输出为 pending-review CSV/JSON，可导入同名工作簿 sheet，专家逐节点审核之后执行 `encode-trees`。GPT 生成内容不能替代 GO/Reactome 证据或专家判断。

## 5. Prototype 缓存

`prototypes/pat_hierarchy.pt` 和 `gat_hierarchy.pt`：字典包含 `features`,`node_ids`,`fingerprint`,`mode`,`encoder`,`model_id`。仅使用同一队列的固定知识树；训练/推理期间冻结。`mode` 对应文本提示变体。仅对实际可信的权重使用 `torch.load(weights_only=True)`。不同编码器实验通过复制配置并修改 `prototype_dir`（如 `prototypes_biobert`）分别缓存；不覆盖原始缓存。
