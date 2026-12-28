# Wave 3 Spatial Tissue Benchmark Report (P7)
- **Generated:** 2026-12-28T11:05:41.733289+00:00
- **Commit:** `2430c24`
- **Dataset:** Real 10x Visium Mouse Brain (`2695` spots, `8051` Delaunay edges).
- **Leakage Control:** Compared random spot split vs **spatially blocked quadrant holdout** with buffer strip (`radius=0.12`).

| Split | Model | Test Accuracy | Boundary Error Rate |
|---|---|---:|---:|
| `random_spot_split` | `non_spatial_mlp` | 0.9822 | 0.0466 |
| `random_spot_split` | `spatial_gcn` | 0.945 | 0.1568 |
| `random_spot_split` | `spatial_gat` | 0.9406 | 0.1695 |
| `random_spot_split` | `spatial_residual_sage` | 0.9851 | 0.0381 |
| `spatial_block_buffered` | `non_spatial_mlp` | 0.9826 | 0.068 |
| `spatial_block_buffered` | `spatial_gcn` | 0.9652 | 0.1359 |
| `spatial_block_buffered` | `spatial_gat` | 0.9677 | 0.1262 |
| `spatial_block_buffered` | `spatial_residual_sage` | 0.9826 | 0.068 |

## Top Spatially Variable Genes (Moran's I Permutation Test, 49 perms)
| Gene | Moran's I | p-value |
|---|---:|---:|
| `Ttr` | 0.9016 | 0.02 |
| `Penk` | 0.8592 | 0.02 |
| `Cck` | 0.8572 | 0.02 |
| `Ppp1r1b` | 0.8566 | 0.02 |
| `Nrgn` | 0.844 | 0.02 |
