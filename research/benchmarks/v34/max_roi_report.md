# ASCLEPIA `v3.4.1-reproducibility` Canonical Benchmark Report (Auto-Generated from JSON Manifest)
- **Canonical Manifest:** `research/results/manifests/v34_max_roi_suite.json`
- **Script SHA-256:** `b97dc3416e093f16de810734f4f20830a7d3fb77cabe95c3de2dd3029e442ff6`
- **HuRI Status:** `not_run_ssl_hostname_mismatch` (distinct from `bioplex3_external_validation`)
- **Policy:** Strictly `in_silico_only=True`, `experimentally_validated=False`.

## 1. Controlled Head-to-Head: `ESM-2 650M` vs `ESM-2 3B` (Exact Same `2998` Proteins)
> Distinct from the full `19,243`-protein `PPI-4` benchmark. Standard deviations below are across **3 seeds `[42, 7, 123]`** (not bootstrap CIs).

| Evaluation | `ESM-2 650M` (mean ± std) | `ESM-2 3B` (mean ± std) | Δ (`3B − 650M`) | `3B` PR-AUC | `3B` Cal. ECE |
|---|---:|---:|---:|---:|---:|
| `functional_node_disjoint` | 0.8623 ± 0.0085 | 0.8641 ± 0.0036 | +0.0018 | 0.8642 | 0.0494 |
| `functional_cluster_disjoint` | 0.8622 ± 0.0023 | 0.8629 ± 0.0078 | +0.0007 | 0.8646 | 0.0427 |
| `physical_escore04_node_disjoint` | 0.8510 ± 0.0069 | 0.8503 ± 0.0071 | -0.0007 | 0.8459 | 0.0702 |

## 2. Zero-Shot Cross-Assay External Validation (`bioplex3_external_validation`, 293T AP-MS)
- Aggregate endpoint-frequency-weighted negative control inside the same BioPlex-tested protein pool (zero BioPlex labels used in training).
- **Important:** Zero-shot with respect to BioPlex labels & external interaction source, **not** an unseen-protein cold-start split; undetected AP-MS pairs are unobserved, not confirmed non-interactions.

| BioPlex 3.0 Subset | Pos Pairs | ROC-AUC (95% bootstrap CI) | PR-AUC | Cosine ROC-AUC |
|---|---:|---|---:|---:|
| All BioPlex 3.0 mapped | 104525 | 0.6301 (0.6277–0.6322) | 0.6704 | 0.5335 |
| Novel BioPlex (0 STRING v12 >=700 overlap) | 89642 | 0.5943 (0.5918–0.5966) | 0.6094 | 0.5203 |

## 3. End-to-End `ESM-2 650M` LoRA (`reported_external_colab_run`)
- Unseen–unseen node-disjoint (`134` pos / `134` neg, 8-bin degree-matched, `0` fallbacks): ROC-AUC `0.7233`, PR-AUC `0.7210`, peak VRAM `2.98 GB`, steps `600`.
- **Provenance note:** 600-step fp16 LoRA JSON was produced in an external Colab T4 session with exact config recorded in esm2_650m_end_to_end_lora_colab; committed template notebook contains 180-step defaults. Marked reported_external_colab_run until reproduced from committed script.

## 4. Large Balanced ClinVar GRCh38 (`60` Genes, >=1-Star Non-Conflicting)
- Evaluated: `9052` / `9600` (`548` 0-star `no assertion criteria provided` excluded).
- 5-fold gene-disjoint GroupKFold: ROC-AUC `0.8900` (`0.8842`–`0.8958`), PR-AUC `0.8884`, ECE `0.0155`.

## 5. `ESMFold` 3D Confidence Check (60-AA KRAS N-Terminal Fragment, *Not* Full Protein)
> Confidence check only: motif-preserving designs match WT (`71.30–73.38` vs `73.21`) and exceed the intentionally weak random control (`42.18`). Does not prove improved stability, binding, or function.

| Candidate | Length | Mean pLDDT | Δ vs WT |
|---|---:|---:|---:|
| `wt_kras_60` | 60 | 73.21 | +0.00 |
| `design_1` | 60 | 73.31 | +0.10 |
| `design_2` | 60 | 71.95 | -1.26 |
| `design_3` | 60 | 71.30 | -1.91 |
| `design_4` | 60 | 73.38 | +0.17 |
| `random_ctrl` | 60 | 42.18 | -31.03 |
