# ASCLEPIA `v3.6.0` Deep Science Verification Report
- **Generated:** 2026-12-29T12:29:34.185964+00:00
- **Policy:** Strictly `in_silico_only=True`, `experimentally_validated=False`.

## 1. Cross-Cohort Real Integration Check (`TCGA-BRCA` & `TCGA-LUAD`)
| Cohort | CNA Only | mRNA Only | Naive Concat Ridge | **`elasticnet_concat`** | Δ vs Best Single |
|---|---:|---:|---:|---:|---:|
| TCGA-BRCA | 0.0563 | 0.1734 | 0.1517 | **0.1973** | **`+0.0239`** |
| TCGA-LUAD | 0.0273 | 0.1418 | 0.1268 | **0.1477** | **`+0.0059`** |

## 2. Paired Bootstrap Statistical Significance (`PPI-3`, `InductivePPIHead` vs Baselines)
| Comparison | Δ ROC-AUC | 95% Paired CI | Two-Sided p |
|---|---:|---|---:|
| `inductive_vs_topsy_turvy_style` | `+0.0093` | `[+0.0060, +0.0125]` | `0.0000` |
| `inductive_vs_dppi_style` | `+0.0041` | `[+0.0008, +0.0076]` | `0.0300` |
| `inductive_vs_dscript_style` | `+0.0223` | `[+0.0180, +0.0265]` | `0.0000` |
| `inductive_vs_pipr_style` | `+0.0321` | `[+0.0280, +0.0364]` | `0.0000` |
| `inductive_vs_cosine` | `+0.2857` | `[+0.2759, +0.2955]` | `0.0000` |
- **Per-protein ranking (`InductivePPIHead`):** MRR = **`0.9154`**, Hit@10 = **`0.9985`** (`n=2745` proteins).

## 3. Hard Missense-Only ClinVar (`n=2602`, `60` Genes) + `ESM-2 650M`
- `grantham_only`: **`0.6578`** | `grantham + biophys deltas`: **`0.7030`** | `+ ESM-2 650M (PCA-16)`: **`0.7000`**

## 4. Phase 13 Bergman Minimal ODE vs Literature Healthy 75g OGTT Curve
- Fitted RMSE: **`21.33 mg/dL`** (`extension_experimental=True`, `clinical_use_permitted=False`).

## 5. Phase 8 Full-Scale Multi-Assay Knowledge Graph (`v2.0.0`)
- Nodes: **`19555`** | Edges: **`100394`** | Multi-source evidence discrepancies flagged: **`107`**
