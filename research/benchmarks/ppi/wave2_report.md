# Wave 2 Protein Intelligence Benchmark Report (P3)
- **Generated:** 2026-12-28T11:02:39.569171+00:00
- **Commit:** `2430c24`
- **Evaluation Protocol:** Strict node-disjoint & k-mer homology-cluster-disjoint (`k=3, Jaccard >= 0.25`), endpoint-matched + training-degree-matched negatives, 3 seeds `[42, 7, 123]`.
- **Important:** STRING `combined_score >= 700` denotes *functional association*, whereas `escore >= 0.4` isolates *experimental/physical evidence*.

## PPI-2 Scale (1,000 Reviewed Human Swiss-Prot Proteins, Degree-Matched)
| Encoder | Split | Model | ROC-AUC (mean ± std) | PR-AUC | ECE |
|---|---|---|---|---|---|
| `biophysical_128d` | `node_disjoint` | `cosine` | 0.5838 ± 0.0311 | 0.6075 | 0.4789 |
| `biophysical_128d` | `node_disjoint` | `seq_mlp` | 0.6767 ± 0.0168 | 0.6795 | 0.043 |
| `biophysical_128d` | `node_disjoint` | `graphsage` | 0.4676 ± 0.035 | 0.4876 | 0.4935 |
| `biophysical_128d` | `node_disjoint` | `gat` | 0.6372 ± 0.0245 | 0.6462 | 0.3351 |
| `biophysical_128d` | `node_disjoint` | `inductive_head` | 0.7085 ± 0.0062 | 0.724 | 0.0972 |
| `biophysical_128d` | `cluster_disjoint` | `cosine` | 0.5649 ± 0.0136 | 0.6011 | 0.4788 |
| `biophysical_128d` | `cluster_disjoint` | `seq_mlp` | 0.6677 ± 0.0105 | 0.6651 | 0.038 |
| `biophysical_128d` | `cluster_disjoint` | `graphsage` | 0.4597 ± 0.0232 | 0.4859 | 0.4985 |
| `biophysical_128d` | `cluster_disjoint` | `gat` | 0.6116 ± 0.0192 | 0.6399 | 0.3568 |
| `biophysical_128d` | `cluster_disjoint` | `inductive_head` | 0.6933 ± 0.0078 | 0.7169 | 0.1021 |
| `esm2_t33_650M_1280d` | `node_disjoint` | `cosine` | 0.6046 ± 0.0175 | 0.6409 | 0.4329 |
| `esm2_t33_650M_1280d` | `node_disjoint` | `seq_mlp` | 0.741 ± 0.0076 | 0.7351 | 0.1048 |
| `esm2_t33_650M_1280d` | `node_disjoint` | `graphsage` | 0.566 ± 0.0203 | 0.5619 | 0.4992 |
| `esm2_t33_650M_1280d` | `node_disjoint` | `gat` | 0.7348 ± 0.0126 | 0.7469 | 0.2051 |
| `esm2_t33_650M_1280d` | `node_disjoint` | `inductive_head` | 0.802 ± 0.006 | 0.8064 | 0.219 |
| `esm2_t33_650M_1280d` | `cluster_disjoint` | `cosine` | 0.6141 ± 0.0122 | 0.6554 | 0.4325 |
| `esm2_t33_650M_1280d` | `cluster_disjoint` | `seq_mlp` | 0.7436 ± 0.0134 | 0.7351 | 0.0958 |
| `esm2_t33_650M_1280d` | `cluster_disjoint` | `graphsage` | 0.5198 ± 0.0042 | 0.5333 | 0.4996 |
| `esm2_t33_650M_1280d` | `cluster_disjoint` | `gat` | 0.74 ± 0.0077 | 0.7459 | 0.2 |
| `esm2_t33_650M_1280d` | `cluster_disjoint` | `inductive_head` | 0.813 ± 0.0091 | 0.8176 | 0.2014 |

## PPI-2 Physical Subset (`escore >= 0.4`, 995 edges, `ESM-2 650M`)
| Model | ROC-AUC (mean ± std) | PR-AUC | ECE |
|---|---|---|---|
| `cosine` | 0.5956 ± 0.0206 | 0.6586 | 0.4402 |
| `seq_mlp` | 0.7551 ± 0.0281 | 0.7365 | 0.0814 |
| `graphsage` | 0.5538 ± 0.0148 | 0.5516 | 0.4998 |
| `gat` | 0.7302 ± 0.027 | 0.7475 | 0.1944 |
| `inductive_head` | 0.8069 ± 0.0104 | 0.8067 | 0.2318 |

## PDB Quality Audit (4 Real RCSB Structures)
| Structure | Residues | Chains | Resolution (Å) | Gaps | High B-factor % | Quality Pass |
|---|---:|---:|---:|---:|---:|---|
| `BRAF_4MNF` | 514 | 2 | 2.8 | 2 | 19.7% | `True` |
| `EGFR_1M17` | 312 | 1 | 2.6 | 1 | 38.5% | `True` |
| `KRAS_4OBE` | 339 | 2 | 1.24 | 0 | 0.6% | `True` |
| `TP53_1TUP` | 585 | 3 | 2.2 | 0 | 8.2% | `True` |
