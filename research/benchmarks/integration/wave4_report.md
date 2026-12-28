# Wave 4 Real Cross-Scale Integration Benchmark Report (P9)
- **Generated:** 2026-12-28T11:07:11.468216+00:00
- **Commit:** `2430c24`
- **Real Target:** Measured TCGA-BRCA RPPA protein expression (`n=458` matched tumors, `49` proteins).
- **Historical note:** Earlier synthetic-target `R²=0.7777` remains strictly a software demo, NOT biological evidence.

## Cross-Scale Ablation (3-Seed Patient-Disjoint Splits)
| Input Scale(s) | Mean RPPA R² (3-seed) | Std | Per-Seed |
|---|---:|---:|---|
| Genomics (CNA only) | 0.0563 | 0.0045 | `[0.0522, 0.0542, 0.0625]` |
| Transcriptomics (mRNA only) | 0.1734 | 0.0176 | `[0.178, 0.1499, 0.1923]` |
| **Integrated (CNA + mRNA)** | **0.1517** | 0.0116 | `[0.15, 0.1385, 0.1667]` |

- **Integrated vs best single-scale delta:** `-0.0217`
- **Zero-shot cross-cohort transfer (BRCA → LUAD, 49 shared proteins):** mean R² = `0.0601` (median `0.0303`).
- **KG Audit:** `53` nodes, `91` edges, contradiction detector probe caught `1` conflict(s).
