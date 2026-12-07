# 论文公式与代码对应索引

源文件为本次上传的论文 LaTeX；按 Methods 中公式出现顺序列出全部 31 个标签。路径以 `src/hibiosaf/` 为基准。

| 序号 | LaTeX label | Python 文件 | 实现位置 |
|---:|---|---|---|
| 1 | `eq:pat_construction` | `data/trees.py` | `AttributeTree` |
| 2 | `eq:pathological_attention` | `models/encoders.py` | `GatedABMIL.forward` |
| 3 | `eq:pathological_aggregation` | `models/encoders.py` | `GatedABMIL.forward` |
| 4 | `eq:pathological_prototypes` | `data/preprocess.py` | `encode_texts / encode_trees` |
| 5 | `eq:gat_construction` | `data/trees.py` | `AttributeTree` |
| 6 | `eq:genomic_encoding` | `models/encoders.py` | `GenomicEncoder.forward` |
| 7 | `eq:genomic_prototypes` | `data/preprocess.py` | `encode_texts / encode_trees` |
| 8 | `eq:knowledge_projection` | `models/knowledge.py` | `HierarchicalKnowledgeInteraction.forward` |
| 9 | `eq:pathological_leaf_interaction` | `models/knowledge.py` | `HierarchicalKnowledgeInteraction.forward` |
| 10 | `eq:genomic_leaf_interaction` | `models/knowledge.py` | `HierarchicalKnowledgeInteraction.forward` |
| 11 | `eq:adaptive_knowledge_injection` | `models/knowledge.py` | `HierarchicalKnowledgeInteraction.forward` |
| 12 | `eq:hierarchical_semantic_attention` | `models/knowledge.py` | `HierarchicalKnowledgeInteraction.forward` |
| 13 | `eq:bottom_up_semantic_aggregation` | `models/knowledge.py` | `HierarchicalKnowledgeInteraction.forward` |
| 14 | `eq:top_down_context_propagation` | `models/knowledge.py` | `HierarchicalKnowledgeInteraction.forward` |
| 15 | `eq:knowledge_enhanced_representations` | `models/knowledge.py` | `HierarchicalKnowledgeInteraction.forward` |
| 16 | `eq:cross_modal_projection` | `models/alignment.py` | `SemanticAlignment.forward` |
| 17 | `eq:semantic_association` | `models/alignment.py` | `SemanticAlignment.forward` |
| 18 | `eq:dynamic_pseudo_labels` | `models/alignment.py` | `SemanticAlignment.forward` |
| 19 | `eq:semantic_matching_probability` | `models/alignment.py` | `SemanticAlignment.forward` |
| 20 | `eq:cross_modal_alignment_loss` | `models/alignment.py` | `SemanticAlignment.forward` |
| 21 | `eq:joint_semantic_weights` | `models/fusion.py` | `AdaptiveGatedFusion.forward` |
| 22 | `eq:marginal_semantic_weights` | `models/fusion.py` | `AdaptiveGatedFusion.forward` |
| 23 | `eq:consensus_semantic_representation` | `models/fusion.py` | `AdaptiveGatedFusion.forward` |
| 24 | `eq:consensus_guided_gating` | `models/fusion.py` | `AdaptiveGatedFusion.forward` |
| 25 | `eq:complementary_feature_fusion` | `models/fusion.py` | `AdaptiveGatedFusion.forward` |
| 26 | `eq:norm_adaptive_integration` | `models/fusion.py` | `AdaptiveGatedFusion.forward` |
| 27 | `eq:dual_modal_context_preservation` | `models/fusion.py` | `AdaptiveGatedFusion.forward` |
| 28 | `eq:final_multimodal_representation` | `models/fusion.py` | `AdaptiveGatedFusion.forward` |
| 29 | `eq:survival_prediction` | `models/survival.py` | `SurvivalHead.forward` |
| 30 | `eq:survival_loss` | `models/survival.py` | `survival_nll` |
| 31 | `eq:total_loss` | `models/survival.py` | `joint_loss` |

## 张量约定

- `H_p`: `[N_p,D_p]`; `z_p`: `[D_p]`; `X_g`: `[N_g,3]`; `H_g`: `[N_g,D_g]`.
- `t_p`, `t_g`: fixed node embeddings; `B`, `k`, `l`, `u`, `u_hat`: modality-specific interaction space.
- `H_tilde_p`: `[M_p,d_p]`; `H_tilde_g`: `[M_g,d_g]`; `A_p`: `[M_p,D]`; `A_g`: `[M_g,D]`.
- `S`, `Y`, `P`, `R`: `[M_g,M_p]`. Row Softmax for P; all-element Softmax for R.
- `beta_p`, `omega_p`: `[M_p]`; `beta_g`, `omega_g`: `[M_g]`; `c`, `f`, `m`: `[D]`; `z_f`: `[D_f]`.
- `hazards`, `S_hat`: `[K]`; `delta=1` event, `delta=0` censor. In code `y` zero-based; prefix log survival indexed at `y+1-delta`.
- PyTorch `nn.Linear` stores its matrix in `[out,in]`; this is the transpose of manuscript row-oriented projection matrices. Shared matrices without explicit bias use `bias=False`.
- Single-patient contributions are averaged exactly over each accumulation chunk, including the final partial chunk.
