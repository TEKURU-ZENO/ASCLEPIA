# ASCLEPIA v1.0 Benchmark & Ablation Report

Generated reproducibly via:
```bash
python experiments/benchmarks/run_all_benchmarks.py
```
Raw output: [`experiments/results/benchmark_v1.json`](../../experiments/results/benchmark_v1.json) (seed=`42`).

> **Scope & Honesty Note**: All numbers below are measured directly from the repository's reference fixtures and synthetic cohorts. They validate software correctness, mathematical invariants, and leak-free evaluation harnesses — **not** general clinical or wet-lab performance claims.

## Summary Results

| Engine | Metric | Measured Value | Baseline / Comparison | Notes |
|---|---|---|---|---|
| **01 Genome** | `KRAS c.35G>A` | `p.G12D`, Grantham `93.77` | Impact prob `0.6341` | Functional impact only (not clinical pathogenicity) |
| **02 Protein** | Node-disjoint PPI (`GATPPI`) | ROC-AUC **`0.6543`** (95% CI `[0.358, 0.929]`), Brier `0.3007` | Cosine baseline ROC-AUC `0.5926`, Brier `0.4867` | `GraphSAGE` got `0.2099` on 12 train nodes — highlights high variance on tiny fixtures and need for full STRING/UniProt |
| **03 Cellular** | HiGHS LP FBA (`asclepia_human_core_v0.4`) | WT biomass `11.3706`, residual **`7.11e-15`** | `HK1+HK2` double KO fitness **`0.0`** | Machine-precision stoichiometric balance |
| **04 Multi-Omics** | PoE-VAE Reconstruction R² | Genomics `0.6865`, Metabolomics `0.6535`, Proteomics `0.6706`, RNA `0.7750` | Full ARI `0.4145` vs Missing-genomics ARI **`0.4145`** | Concat PCA ARI `0.4560`; unimodal PCA `0.3727–0.5532` |
| **04 Multi-Omics** | Contrastive InfoNCE Retrieval | `genomics→metabolomics` R@1 **`0.3333`**, R@5 **`0.8667`**, median rank **`2.0`** | Random chance R@1 ≈ `0.033` | Strong cross-modal alignment |
| **05 Spatial Tissue** | Held-out Domain Accuracy | `SpatialDomainGCN` **`0.9000`** | `NonSpatialMLP` `1.0000` (`gain = -0.10`) | 2-hop GCN slightly oversmooths 1-spot boundary ring |
| **05 Spatial Tissue** | Top LR Interaction | `CXCL12 → CXCR4` (`2.7069`) | `immune_niche → immune_niche` | Curated chemotaxis/immune pair |
| **06 Design** | Motif-Preserving Candidates | 6 valid, novelty `0.10`, diversity `0.1733`, top score `0.9985` | `in_silico_only = True` | Not experimentally validated |
| **07 Integration** | **Independent vs Integrated Ablation** | Integrated **R² = `0.7777`** | Best single scale (`cellular`): `0.4324` | **+`0.3453` R² gain** on synthetic multi-scale target |
| **07 Integration** | Scale Transitions (`KRAS`) | `["supported", "supported", "unsupported"]` | Organism explicitly gated | No fabricated organism-level phenotypes |

## Key Takeaways
1. **Leak-free evaluation exposes real variance**: The small 16-protein node-disjoint split shows wide CIs (`[0.358, 0.929]`) and clear `GraphSAGE` vs `GATPPI` sensitivity, motivating full-scale STRING + homology-clustered benchmarks next.
2. **Modality-dropout training works**: Dropping genomics at inference retained identical PoE-VAE clustering ARI (`0.4145`) on the matched synthetic cohort.
3. **Cross-scale signal gain**: On tasks driven jointly by genome, protein, and cellular features, fusing scales yielded `+0.3453` R² over the strongest single-scale baseline.
