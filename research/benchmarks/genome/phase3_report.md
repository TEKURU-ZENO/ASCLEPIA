# Phase 3 Genome Research Report — Remediated ClinVar (Deduplicated, Tier-Stratified & Missense-Only)
- **Unique ≥1-star non-conflicting SNVs:** `9052` (duplicates removed: `0`, genes: `60`)
- **Consequence breakdown:** `{'missense': 2602, 'stop_gained': 1595, 'unparsed_or_noncoding': 2456, 'synonymous': 2399}`
- **VEP runtime verified canonical variants:** `6`

## 1. Feature Ablation (5-Fold Gene-Disjoint GroupKFold + Nested Calibration)
| Feature Set | ROC-AUC (95% CI) | PR-AUC | Brier | ECE |
|---|---|---:|---:|---:|
| `consequence_only_no_grantham` | **0.8726** (0.8668–0.8793) | 0.8557 | 0.1337 | 0.0062 |
| `grantham_only` | **0.8800** (0.8732–0.8864) | 0.8800 | 0.1360 | 0.0581 |
| `full_grantham_consequence_missingness` | **0.8900** (0.8843–0.8958) | 0.8884 | 0.1284 | 0.0161 |

## 2. Stratified by ClinVar Review-Status Tier (1-Star vs 2-Star)
| Tier | n Variants | n Genes | ROC-AUC | PR-AUC | ECE |
|---|---:|---:|---:|---:|---:|
| `1_star` | 1783 | 60 | **0.8658** | 0.9030 | 0.0152 |
| `2_star` | 7269 | 60 | **0.8909** | 0.8822 | 0.0113 |

## 3. Hard Missense-Only Subset (`n=2602`, no stop-gain/synonymous shortcuts)
- Grantham-only ROC-AUC: **`0.6579`** (`0.6362`–`0.6794`), PR-AUC `0.7752`, ECE `0.0408`
