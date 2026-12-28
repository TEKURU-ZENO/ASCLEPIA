# Wave 3 Multi-Omics Cross-Cohort Benchmark Report (P6)
- **Generated:** 2026-12-28T11:05:30.444860+00:00
- **Commit:** `2430c24`
- **Cohorts:** Trained on real matched `TCGA-BRCA` (n=458, patient-disjoint split 344/114); zero-shot external validation on **`TCGA-LUAD`** (n=307, patient overlap = **0**).

## Cross-Modal Retrieval (mRNA → RPPA Proteomics, InfoNCE)
| Cohort | n | R@1 (95% CI) | R@5 (95% CI) | Random R@5 |
|---|---:|---|---|---:|
| TCGA-BRCA (held-out) | 114 | 0.1842 (0.114–0.2458) | 0.3947 (0.3068–0.4737) | 0.0439 |
| TCGA-LUAD (external) | 307 | 0.0261 (0.013–0.0424) | 0.0945 (0.0651–0.1271) | 0.0163 |

## PoE-VAE vs Linear Baselines & Missingness Robustness
- **PoE-VAE BRCA recon R²**: `{'transcriptomics': 0.3496, 'proteomics': 0.33, 'genomics': 0.1747}` | **LUAD external recon R²**: `{'transcriptomics': 0.2113, 'proteomics': 0.2321, 'genomics': 0.1468}`
- **Silhouette (external LUAD)**: PoE-VAE = `0.1123` vs FactorAnalysis (MOFA+-style) = `0.0859` vs Concat-PCA = `0.1209`
- **MNAR drop proteomics (high-expression tumors, BRCA/LUAD latent cosine)**: `0.9352` / `0.9262`
