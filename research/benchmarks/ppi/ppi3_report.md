# PPI-3 Scale Benchmark Report (5000 Reviewed Human Proteins, Colab T4 `ESM-2 650M`)
- **Generated:** 2026-12-28T15:38:15.215829+00:00
- **Proteome Coverage (approx):** `24.5%` (5000 / ~20,400)
- **Edges:** `26350` functional (`>=700`) / `13638` physical (`escore >= 0.4`)
- **Homology Clusters (`k=3, J>=0.25`):** `4721`

| Split | InductivePPIHead ROC-AUC | PR-AUC | Raw ECE | Calibrated ECE | GAT | GraphSAGE | Cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| `node_disjoint` | 0.8657 ± 0.0043 | 0.8681 | 0.0692 | 0.042 | 0.6928 | 0.514 | 0.58 |
| `cluster_disjoint` | 0.8662 ± 0.0029 | 0.8661 | 0.0705 | 0.0423 | 0.6982 | 0.5252 | 0.5791 |

- **Physical subset (`escore >= 0.4`, 13638 edges):** InductivePPIHead ROC-AUC = `0.8622 ± 0.0071`, calibrated ECE = `0.0499`
