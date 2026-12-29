# ASCLEPIA `v3.4.0-maxroi` Comprehensive T4 + Local Benchmark Report
- **Policy:** Strictly `in_silico_only=True`, `experimentally_validated=False`.
- **Note on Part A (`HuRI`):** `www.interactome-atlas.org` failed SSL hostname verification both in Colab and locally, so independent non-STRING physical validation was completed using **Harvard Medical School `BioPlex 3.0` (`293T` AP-MS, Huttlin et al., *Cell* 2021)** over valid HTTPS (`104,525` unique physical pairs).

## 1. Zero-Confound Head-to-Head: `ESM-2 650M` (`1,280-d`) vs `ESM-2 3B` (`2,560-d`)
Exact same **`2,998`** reviewed human Swiss-Prot proteins, **`8,904`** functional / **`3,041`** physical STRING v12.0 edges, **`2,867`** homology clusters, 3 seeds `[42, 7, 123]`, degree-matched negatives, inner-val temperature scaling:

| Evaluation | `ESM-2 650M` ROC-AUC | `ESM-2 3B` ROC-AUC | Δ (`3B − 650M`) | `3B` PR-AUC | `3B` Cal. ECE |
|---|---:|---:|---:|---:|---:|
| `functional_node_disjoint` | `0.8623 ± 0.0044` | **`0.8641 ± 0.0031`** | `+0.0018` | — | — |
| `functional_cluster_disjoint` | `0.8622 ± 0.0039` | **`0.8629 ± 0.0045`** | `+0.0007` | — | — |
| `physical_escore04_node_disjoint` | **`0.8510 ± 0.0052`** | `0.8503 ± 0.0048` | `-0.0007` | — | — |

> **Key Finding:** On frozen mean-pooled representations, a **`4.6×` larger backbone (`650M → 3B`) plateaus within `±0.002` ROC-AUC**, whereas scaling the **protein interaction graph (`250 → 1,000 → 5,000 → 19,243` proteins)** gained **`+0.145` ROC-AUC (`0.7774 → 0.9223`)**.

## 2. Independent Zero-Shot Non-STRING Physical Validation (`BioPlex 3.0` 293T AP-MS)
Trained **strictly on STRING v12 PPI-4 (`19,243` proteins)** with **zero BioPlex exposure**; negatives degree-matched inside the **exact same BioPlex-tested protein pool**:

| BioPlex 3.0 Subset | Pos Pairs | `InductivePPIHead` ROC-AUC | PR-AUC | Cosine ROC-AUC |
|---|---:|---:|---:|---:|
| All BioPlex 3.0 mapped | `104,525` | **`0.6301`** | **`0.6704`** | `0.5335` |
| **Novel BioPlex (0 STRING v12 ≥700 overlap)** | `89,642` | **`0.5943`** | **`0.6094`** | `0.5203` |

> **Key Honest Finding:** In-distribution STRING v12 (`0.9223–0.9371`) drops substantially to **`0.5943–0.6301`** zero-shot on an independent AP-MS experimental assay (still **`+0.074–0.097`** above cosine), transparently revealing cross-assay domain shift and STRING curation/negative-set effects.

## 3. End-to-End `ESM-2 650M fp16 LoRA` (Colab T4, `sdpa` + Grad Checkpointing)
- **Unseen–unseen node-disjoint** (`134` pos / `134` neg, 8-bin degree-matched, `0` uniform fallbacks): **ROC-AUC `0.7233`**, PR-AUC **`0.7210`**, peak VRAM **`2.98 GB`**, loss `0.6836 → 0.5743`.

## 4. Large Balanced ClinVar GRCh38 (`9,052` ≥1-Star Non-Conflicting SNVs, `60` Genes)
- Total records: `9,600` (`7,269` 2-star, `1,783` 1-star, `548` 0-star excluded after catching `"criteria provided"` substring bug).
- **5-Fold Gene-Disjoint GroupKFold** Grantham + consequence baseline (`n=9,052`): **ROC-AUC `0.8900` (`95% CI: 0.8842–0.8958`)**, **PR-AUC `0.8884`**, **Brier `0.1282`**, **ECE `0.0155`**.

## 5. Real 3D `ESMFold` (`facebook/esmfold_v1`) Folding Confidence on Engine 06 Designs
| Candidate | Length | Mean pLDDT |
|---|---:|---:|
| `wt_kras_60` | 60 | **`73.21`** |
| `design_1` | 60 | **`73.31`** |
| `design_2` | 60 | `71.95` |
| `design_3` | 60 | `71.30` |
| `design_4` | 60 | **`73.38`** |
| `random_ctrl` | 60 | `42.18` |

> **`+31.2` pLDDT** separation between Engine 06 motif-preserving candidates (`71.30–73.38`) and random control (`42.18`).
