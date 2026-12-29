# ASCLEPIA `v3.7.0-validated` Canonical Audit-Closure Report (Auto-Generated)
- **Git Commit:** `7256cbae43771301303b8eec10a1d460176f713a` (`git_dirty=False`, `run_grade=release_clean`)
- **Script SHA-256:** `83a1fe6b839b0369c3177f2081bdee886b61c4c1cd8d2fae15d5a011b490b78f`
- **Policy:** Strictly `in_silico_only=True`, `experimentally_validated=False`.

## P1 — 3-Seed PPI-3 Paired Cluster Bootstrap (`B=5,000`, Holm–Bonferroni) & Query-Level Ranking
- **Protocol:** Embedding-space architectural reproductions (not official upstream raw-weight CLIs). 3 independent seeds [42,7,123], B=5,000 protein-cluster-aware bootstrap, Holm-Bonferroni corrected.

| Comparison (`InductivePPIHead` vs) | Δ ROC-AUC (3-seed pooled) | 95% Cluster CI | Raw p Bound | Holm p |
|---|---:|---|---:|---:|
| `inductive_vs_topsy_turvy_style` | `+0.0064` | `[+0.0035, +0.0095]` | `0.00040` | `0.00200` |
| `inductive_vs_dppi_style` | `+0.0053` | `[+0.0027, +0.0082]` | `0.00040` | `0.00200` |
| `inductive_vs_dscript_style` | `+0.0269` | `[+0.0224, +0.0321]` | `0.00040` | `0.00200` |
| `inductive_vs_pipr_style` | `+0.0301` | `[+0.0263, +0.0337]` | `0.00040` | `0.00200` |
| `inductive_vs_cosine` | `+0.2972` | `[+0.2843, +0.3101]` | `0.00040` | `0.00200` |
- **Query-level partner ranking** (`500` / `5000` queries, fixed `100` negatives/query): **MRR=`0.5663`**, **Hit@1=`0.4420`**, **Hit@5=`0.7180`**, **Hit@10=`0.8000`**.

## P2 — True Bidirectional Cross-Cohort Transfer (`TCGA-BRCA ↔ TCGA-LUAD`)
| Regime | `cna_only` R² | `mrna_only` R² | `naive_concat_ridge` R² | `elasticnet_concat` R² |
|---|---:|---:|---:|---:|
| Zero-shot BRCA → LUAD | -0.0055 | 0.0655 | 0.0601 | **0.1214** |
| Zero-shot LUAD → BRCA | -0.0044 | 0.0472 | 0.0424 | **0.0887** |
| Pooled → BRCA held-out | 0.0467 | 0.1782 | 0.1529 | **0.1952** |
| Pooled → LUAD held-out | 0.0249 | 0.1541 | 0.1401 | **0.1757** |

## P3 — Multi-Assay KG `v2.1` (`STRING` + `BioPlex 293T` + `BioPlex HCT116`)
- **Nodes:** `19555` | **Edges:** `367012` | **Resolved multi-source pairs:** `28675`
- **Edges by source DB:** `{'curated_reference': 20, 'UniProt': 16, 'OpenTargets_curated': 8, 'Ensembl': 8, 'Reactome_curated': 16, 'STRING_fixture': 24, 'STRING': 197480, 'BioPlex_293T': 104525, 'BioPlex_HCT116': 64613, 'asclepia_human_core': 1, 'ChEMBL_curated': 5, 'BiGG': 296}`

## P4 — Residue-Specific `ESM-2 650M` Masked-Marginal LLR (`n=600` Exact UniProt Missense, `22` Genes)
- **Zero-shot `ESM-2 650M` LLR:** **`0.9152`** (PR `0.9680`, ECE `0.1415`)
- **5-Fold Gene-Disjoint:** Grantham `0.6682` | Biophys `0.6952` | **Combined Phys + LLR `0.9050`**

## P5 — Bergman Minimal ODE Independent Curve Validation
- Healthy calibration RMSE: `20.15 mg/dL` | **Held-out IGT validation RMSE: `51.55 mg/dL`** (vs single-exp baseline `49.48 mg/dL`) | Jacobian cond: `2885.1`.
