# Phase 2 Protein Research Report — Published Baselines & BioPlex 3.0 `HCT116` Transfer
- **Generated:** 2026-12-29T12:16:52.581429+00:00
- **Commit:** `dac744e` (dirty=`True`)
- **Policy:** Strictly `in_silico_only=True`, `experimentally_validated=False`.

## 1. Standardized PPI-3 Benchmarks (5,000 Proteins, 26,350 Edges, 3-Seed Degree-Matched)
| Method | Family | ROC-AUC (mean ± std) | PR-AUC | Cal. ECE | Mean Runtime (s) |
|---|---|---:|---:|---:|---:|
| `cosine` | `sequence_only` | **0.5766 ± 0.0060** | 0.6170 | 0.4350 | 1.24 |
| `dppi_style` | `sequence_only` | **0.8611 ± 0.0037** | 0.8629 | 0.0377 | 2.46 |
| `pipr_style` | `sequence_only` | **0.8408 ± 0.0018** | 0.8389 | 0.0629 | 4.20 |
| `dscript_style` | `sequence_only` | **0.8441 ± 0.0062** | 0.8411 | 0.0599 | 2.60 |
| `topsy_turvy_style` | `sequence_only` | **0.8626 ± 0.0058** | 0.8660 | 0.0522 | 2.63 |
| `inductive_head` | `sequence_only` | **0.8710 ± 0.0049** | 0.8751 | 0.0473 | 2.30 |
| `common_neighbors` | `network_only` | 0.5000 ± 0.0000 | — | — | — |
| `jaccard` | `network_only` | 0.5000 ± 0.0000 | — | — | — |
| `adamic_adar` | `network_only` | 0.5000 ± 0.0000 | — | — | — |
| `resource_allocation` | `network_only` | 0.5000 ± 0.0000 | — | — | — |

## 2. BioPlex 3.0 Cross-Cell-Line (`293T → HCT116`) & Multi-Assay Transfer
- Counts: `{'hct116_all': 64613, 'hct116_specific_not_293t': 44639, 'hct116_novel': 42055}`
- Degree diagnostics (`pos` vs `neg` weighted pool): `{'pos_mean_pair_deg': 86.68, 'neg_mean_pair_deg': 83.74, 'pos_median_pair_deg': 70.0, 'neg_median_pair_deg': 62.0}`

| Training Regime | HCT116 All ROC-AUC | HCT116-Specific (not 293T) | **Novel (neither 293T nor STRING)** |
|---|---:|---:|---:|
| `string_only` | 0.6521 | 0.6108 | **0.5936** |
| `bioplex_293t_only` | 0.7494 | 0.7107 | **0.6952** |
| `multi_assay_string_plus_293t` | 0.7550 | 0.7048 | **0.6875** |
