# Software Requirements Specification (SRS) — ASCLEPIA v1.0

## 1. Functional Requirements
- **FR-01 Core Contracts**: All engines implement `BaseBiologicalEngine` with Pydantic v2 typed input/output contracts, provenance records, uncertainty estimates, and `in_silico_only=True` flags.
- **FR-02 Engine 01 (Genome)**: FASTA/VCF parsing, parsimony variant normalization, CDS/codon mutation annotation, k-mer/DNABERT-2 adapter embeddings, Shannon conservation, K2P/UPGMA phylogeny, group-split variant functional impact model (separated from clinical pathogenicity).
- **FR-03 Engine 02 (Protein)**: FASTA QC, Bio.PDB contact analysis, cached biophysical/ESM-2 adapter embeddings, leak-free node-disjoint GraphSAGE/GAT PPI evaluation, mutation stability proxy.
- **FR-04 Engine 03 (Cellular)**: Exact HiGHS LP FBA & FVA, GPR boolean gene knockouts, single-cell log1p normalization/PCA/Ridge GRN inference, Hill-kinetic MAPK/p53 ODE dynamics with parameter sensitivity.
- **FR-05 Engine 04 (Multi-Omics)**: Strict matched-sample validation, modality-specific normalization (log-CPM, Pareto, z-score), Product-of-Experts Multi-Modal VAE with modality dropout, contrastive InfoNCE retrieval, unimodal & concat baselines.
- **FR-06 Engine 05 (Spatial Tissue)**: k-NN/radius spatial graphs, Moran's I, permutation neighborhood enrichment, ligand-receptor scoring, SpatialDomainGCN vs NonSpatialMLP baseline.
- **FR-07 Engine 06 (Biological Design)**: Motif-preserving evolutionary optimization, PyTorch Protein Sequence VAE baseline, chemical liability/developability filters, novelty/diversity reporting, mandatory in-silico safety disclaimer.
- **FR-08 Knowledge Graph & Engine 07 (Integration)**: Typed multi-scale KG (NetworkX default + optional Neo4j adapter), explicit `SUPPORTED` / `PARTIAL` / `UNSUPPORTED` / `INSUFFICIENT_EVIDENCE` scale transitions, Monte Carlo uncertainty propagation, graceful halt on missing mappings.
- **FR-09 Agentic Layer**: Stateful LangGraph workflow (`Planner`, `Data`, `Omics`, `Simulation`, `Analysis` agents) executing deterministically without requiring an LLM API key.
- **FR-10 API & UI**: FastAPI REST service (`/api/*`) with caching, async job tracking, optional `X-API-Key` auth, and React + TypeScript Research Console (`frontend/`).

## 2. Non-Functional Requirements
- **Reproducibility**: Explicit seeds, config hashes, input checksums, provenance DAGs.
- **Scientific Integrity**: Zero silent fabrication of unsupported biological effects or experimental validation claims.
- **Modularity**: Zero mandatory external daemons (Neo4j, Redis, MLflow, LLM APIs are strictly opt-in).
