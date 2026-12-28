# ASCLEPIA — Verified Summary Benchmark Tables (Auto-Generated from Manifests)
- **Generated:** 2026-12-28T11:07:18.676294+00:00
- **Commit:** `2430c24`
- **Policy:** `in_silico_only=True`, `experimentally_validated=False`. Historical/superseded runs explicitly marked.

## 1. Protein Intelligence — PPI-2 (1,000 Reviewed Human Proteins, Degree-Matched, 3 Seeds)
| Encoder | Split | InductivePPIHead | Seq-MLP | GAT | GraphSAGE | Cosine |
|---|---|---:|---:|---:|---:|---:|
| `biophysical_128d` | `node_disjoint` | 0.7085 | 0.6767 | 0.6372 | 0.4676 | 0.5838 |
| `biophysical_128d` | `cluster_disjoint` | 0.6933 | 0.6677 | 0.6116 | 0.4597 | 0.5649 |
| `esm2_t33_650M_1280d` | `node_disjoint` | 0.802 | 0.741 | 0.7348 | 0.566 | 0.6046 |
| `esm2_t33_650M_1280d` | `cluster_disjoint` | 0.813 | 0.7436 | 0.74 | 0.5198 | 0.6141 |

## 2. Genome & Evolution — ClinVar Leave-One-Gene-Out SNV Benchmark
| Encoder | ROC-AUC | PR-AUC | Brier | ECE |
|---|---:|---:|---:|---:|
| `grantham_only` | 0.9306 | 0.898 | 0.1104 | 0.1475 |
| `kmer_4_dna_64d` | 0.8195 | 0.8344 | 0.2123 | 0.1867 |
| `nt_500m_human_ref` | 0.6371 | 0.613 | 0.2857 | 0.2077 |
| `nt_500m_zero_shot_cos` | 0.5466 | 0.5025 | 0.386 | 0.3712 |

## 3. Cellular Simulation — BiGG Verified Stoichiometric Models
| Model | Reactions | Objective / Check | Observed Ref |
|---|---:|---|---|
| `e_coli_core` | 95 | WT biomass = `0.873922` hr⁻¹ | `0.8739` hr⁻¹ |
| `iAB_RBC_283` (human) | 469 | Zero-C loop = `False`, Glc=1 ATP = `2.0` | `2.0` ATP/Glc |

## 4. Multi-Omics — Cross-Cohort Retrieval (`mRNA → RPPA`, Patient Overlap = 0)
| Cohort | n | R@1 | R@5 | Random R@5 |
|---|---:|---:|---:|---:|
| TCGA-BRCA (held-out) | 114 | 0.1842 | 0.3947 | 0.0439 |
| TCGA-LUAD (external) | 307 | 0.0261 | 0.0945 | 0.0163 |

## 5. Spatial Tissue — Real 10x Visium Mouse Brain (Buffered Spatial Block Holdout)
| Split | NonSpatialMLP | GCN | GAT | ResidualSAGE |
|---|---:|---:|---:|---:|
| `random_spot_split` | 0.9822 | 0.945 | 0.9406 | 0.9851 |
| `spatial_block_buffered` | 0.9826 | 0.9652 | 0.9677 | 0.9826 |

## 6. System Integration — REAL TCGA-BRCA RPPA Target Ablation (Zero Synthetic Target)
| Scale Input | Mean R² (3-seed) | Std |
|---|---:|---:|
| CNA only | 0.0563 | 0.0045 |
| mRNA only | 0.1734 | 0.0176 |
| Integrated (CNA + mRNA) | 0.1517 | 0.0116 |
