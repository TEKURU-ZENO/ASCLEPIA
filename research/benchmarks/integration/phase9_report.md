# Phase 9 Cross-Scale Integration Ablation (Real TCGA-BRCA RPPA, `n=458`, `49` Proteins)
> Historical synthetic target `R²=0.7777` remains strictly a software demo.

| Model / Fusion Strategy | Mean R² (3-seed) | Std | Δ vs Best Single (`mRNA`) |
|---|---:|---:|---:|
| `cna_only` | **0.0563** | 0.0045 | `-0.1171` |
| `mrna_only` | **0.1734** | 0.0176 | `+0.0000` |
| `naive_concat_ridge` | **0.1517** | 0.0116 | `-0.0217` |
| `elasticnet_concat` | **0.1973** | 0.0109 | `+0.0239` |
| `gated_cv_fusion` | **0.1720** | 0.0148 | `-0.0014` |
| `mlp_concat` | **-0.1577** | 0.0163 | `-0.3311` |
