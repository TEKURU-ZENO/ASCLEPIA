# Wave 2 Genome & Evolution Benchmark Report (P4)
- **Generated:** 2026-12-28T11:02:45.205814+00:00
- **Commit:** `2430c24`
- **Split:** Strict Leave-One-Gene-Out (LOGO) across exact Ensembl GRCh38 CDS transcripts (prevents same-gene/positional leakage).
- **Important:** ClinVar pathogenicity is a clinical classification task, distinct from biochemical enzyme/stability impact.

## ClinVar Review-Status Audit (`clinvar_reviewed.json`, n=600)
| Review Status | Count |
|---|---:|
| `criteria provided, single submitter` | 558 |
| `criteria provided, multiple submitters, no conflicts` | 27 |
| `criteria provided, conflicting classifications` | 8 |
| `missing` | 3 |
| `no classification provided` | 3 |
| `no assertion criteria provided` | 1 |

## Leave-One-Gene-Out ClinVar SNV Benchmark (n=205 variants, 6 genes)
| Model / Encoder | ROC-AUC (95% CI) | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| `grantham_only` | 0.9306 (0.8948–0.9618) | 0.898 | 0.1104 | 0.1475 |
| `kmer_4_dna_64d` | 0.8195 (0.7753–0.8629) | 0.8344 | 0.2123 | 0.1867 |
| `nt_500m_human_ref` | 0.6371 (0.5613–0.7173) | 0.613 | 0.2857 | 0.2077 |
| `nt_500m_zero_shot_cos` | 0.5466 (0.4628–0.6248) | 0.5025 | 0.386 | 0.3712 |
