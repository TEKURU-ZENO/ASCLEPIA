# ASCLEPIA v1.0 Model Cards

## 1. GraphSAGE & GAT PPI Link Predictors (`protein_engine`)
- **Task**: Binary protein-protein interaction link prediction.
- **Split strategy**: Strictly **node-disjoint** (held-out proteins absent from training message passing).
- **Baseline**: Raw embedding cosine similarity.
- **Limitations**: Default benchmark runs on the 16-protein reference signaling fixture; scale to full STRING/UniProt with homology-clustered splits before drawing general conclusions.

## 2. Variant Functional Impact Classifier (`genome_engine`)
- **Task**: Functional perturbation probability (**explicitly distinct from ACMG clinical pathogenicity**).
- **Features**: Consequence severity prior, Grantham distance, truncating indicator, conservation score, relative codon position.
- **Split strategy**: Gene/group-aware splitting.

## 3. Core Central Carbon FBA & Hill-Kinetic ODE (`cellular_engine`)
- **Type**: Mechanistic stoichiometric LP (SciPy HiGHS) + RK45 ODE system.
- **Scope**: Compact mass/redox-balanced central carbon model (`asclepia_human_core_v0.4`) and 5-species MAPK/ERK + p53 feedback ODE.
- **Limitations**: Not a replacement for genome-scale Human-GEM / Recon3D models.

## 4. Product-of-Experts Multi-Modal VAE & Contrastive Encoder (`multiomics_engine`)
- **Task**: Joint latent space representation, missing-modality robustness, cross-modal retrieval.
- **Baselines**: Unimodal PCA and naive concatenation PCA.
- **Limitations**: Offline benchmark uses synthetic matched 4-omics cohort; validate on TCGA/ROSMAP for real cohort claims.

## 5. Spatial Domain GCN (`tissue_engine`)
- **Task**: Spot-level spatial domain classification on k-NN tissue adjacency graphs.
- **Baseline**: Expression-only NonSpatialMLP.
- **Known limitation**: 2-hop isotropic GCN smoothing can blur 1-spot-thin boundary niches (e.g., immune ring) relative to MLP when marker expression is already high-SNR.

## 6. Protein Sequence VAE & Evolutionary Biophysical Optimizer (`design_engine`)
- **Safety**: Strictly *in silico* research only. Zero experimental binding/efficacy validation.
