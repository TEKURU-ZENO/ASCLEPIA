# PPI-4 Full Human Proteome Benchmark (19243 Reviewed Proteins, `94.3%` Coverage)
- **Generated:** 2026-12-28T16:42:40.371470+00:00
- **Edges:** `197480` functional (`>=700`) / `76169` physical (`escore >= 0.4`)
- **Homology Clusters (`k=3, J>=0.25`):** `16258`

| Split | InductivePPIHead ROC-AUC | PR-AUC | Raw ECE | Calibrated ECE | Cosine |
|---|---:|---:|---:|---:|---:|
| `node_disjoint` | 0.9223 ± 0.0013 | 0.9303 | 0.0489 | 0.0382 | 0.5948 |
| `cluster_disjoint` | 0.9168 ± 0.0043 | 0.9247 | 0.0477 | 0.0376 | 0.5969 |

- **Physical subset (`escore >= 0.4`, 76169 edges):** InductivePPIHead ROC-AUC = `0.9371 ± 0.0011`, PR-AUC = `0.9464`, calibrated ECE = `0.0464`
