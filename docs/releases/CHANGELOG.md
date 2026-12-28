# ASCLEPIA Changelog

## v1.0.0 — Research Release (Phases 0–8 Complete)
- **Phase 0 (`v0.1`)**: Core infrastructure, YAML/Pydantic config, typed contracts, dataset/model registries, provenance DAG tracker, experiment tracker, Docker setup.
- **Phase 1 (`v0.2`)**: Protein Intelligence Engine — FASTA/QC, cached embeddings (ESM-2 adapter + biophysical spectral fallback), Bio.PDB structure analysis, node-disjoint GraphSAGE/GAT PPI evaluation, mutation stability proxy.
- **Phase 2 (`v0.3`)**: Genome & Evolution Engine — VCF normalization, CDS/codon mutation annotation (`KRAS p.G12D`, `TP53 p.R175H`, `BRAF p.V600E`), k-mer/DNABERT-2 adapter, Shannon conservation, K2P/UPGMA phylogeny, group-split functional impact classifier.
- **Phase 3 (`v0.4`)**: Cellular Simulation Engine — HiGHS LP FBA & FVA on redox-balanced central carbon model, GPR boolean gene knockouts, single-cell PCA + Ridge GRN inference, Hill-kinetic MAPK/p53 ODE dynamics & parameter sensitivity.
- **Phase 4 (`v0.5`)**: Multi-Omics Intelligence Engine — strict sample matching, modality-specific normalization, PoE Multi-Modal VAE with modality dropout, contrastive InfoNCE retrieval, unimodal & concat baselines.
- **Phase 5 (`v0.6`)**: Spatial Tissue Modeling Engine — k-NN/radius graphs, Moran's I, permutation neighborhood enrichment, ligand-receptor communication scoring, SpatialDomainGCN vs NonSpatialMLP.
- **Phase 6 (`v0.7`)**: Biological Design Engine — motif-preserving evolutionary optimization, PyTorch Sequence VAE, chemical liability/developability profile, diversity/novelty, mandatory in-silico safety notices.
- **Phase 7 (`v0.8–v0.9`)**: Biological Knowledge Graph (NetworkX + optional Neo4j adapter), Engine 07 Integration Engine with explicit unsupported/insufficient-evidence stopping & Monte Carlo uncertainty propagation, pipelines, deterministic LangGraph multi-agent orchestrator.
- **Phase 8 (`v1.0`)**: FastAPI service layer (all blueprint routes, caching, jobs, optional API key auth), React + TypeScript Research Console, benchmark & ablation suite, end-to-end validation Scenarios A–E, SRS/model cards/dataset catalog/paper outline/IP notes.
