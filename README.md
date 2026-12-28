# ASCLEPIA

**Adaptive System for Cellular & Life-scale Engineering and Intelligent Analysis**

> **In-Silico Research Notice**: ASCLEPIA is a computational research framework. All model predictions, simulations, and generated candidates are *in silico* hypotheses — not experimentally validated molecules or clinical diagnoses.

---

## Architecture (3 Innovation Layers)

1. **Layer 1 — Biological Intelligence (Engines 01–06)**
   - **01 Genome & Evolution Engine** (`engines/genome_engine`): VCF/FASTA parsing, variant normalization, CDS/codon mutation annotation (`KRAS p.G12D`, `TP53 p.R175H`, `BRAF p.V600E`), k-mer/DNABERT-2 adapter embeddings, Shannon conservation, K2P/UPGMA phylogeny, group-split functional impact model.
   - **02 Protein Intelligence Engine** (`engines/protein_engine`): Sequence QC, cached biophysical/ESM-2 adapter embeddings, Bio.PDB contact analysis, leak-free node-disjoint GraphSAGE/GAT PPI evaluation, stability proxy.
   - **03 Cellular Simulation Engine** (`engines/cellular_engine`): Exact HiGHS LP Flux Balance Analysis & FVA on a redox-balanced core central carbon model, GPR boolean gene knockouts, single-cell normalization/PCA/Ridge GRN inference, Hill-kinetic MAPK/p53 ODE dynamics & sensitivity analysis.
   - **04 Multi-Omics Intelligence Engine** (`engines/multiomics_engine`): Strict matched-sample validation, modality-specific normalization, Product-of-Experts Multi-Modal VAE with modality dropout, contrastive InfoNCE cross-modal retrieval, unimodal & concat baselines.
   - **05 Spatial Tissue Modeling Engine** (`engines/tissue_engine`): k-NN/radius spatial graphs, Moran's I autocorrelation, permutation neighborhood enrichment, ligand-receptor communication scoring, SpatialDomainGCN vs NonSpatialMLP baseline.
   - **06 Biological Design Engine** (`engines/design_engine`): Motif-preserving evolutionary optimization, PyTorch Sequence VAE baseline, chemical liability/developability filters, novelty/diversity reporting, mandatory safety notices.
2. **Layer 2 — Cross-Scale Intelligence**
   - **Biological Knowledge Graph** (`knowledge_graph/`): Typed NetworkX graph (with Cypher export & optional Neo4j adapter).
   - **07 System Integration & Simulation Engine** (`engines/integration_engine`): Cross-scale propagation, Monte Carlo uncertainty bounds, provenance DAGs, and explicit `INSUFFICIENT_EVIDENCE` / `UNSUPPORTED` transition gates.
3. **Layer 3 — Autonomous Scientific Intelligence**
   - **LangGraph Agentic Orchestrator** (`agents/`): Deterministic `Planner → Data → Omics → Simulation → Analysis` workflow (runs fully offline without an LLM API key).
   - **FastAPI Backend** (`api/`) & **React + TypeScript Research Console** (`frontend/`).

---

## Quickstart

```bash
# Install dependencies
pip install -r requirements.txt
pip install --no-deps -e .

# Run full test suite (unit, integration, end-to-end Scenarios A-E)
python -m pytest

# Run reproducible benchmarks & cross-scale ablation
python experiments/benchmarks/run_all_benchmarks.py

# Start FastAPI server (OpenAPI docs at http://localhost:8000/docs)
uvicorn api.server:app --reload --port 8000

# Start React Research Console (http://localhost:5173)
cd frontend && npm install && npm run dev
```

---

## API Endpoints

| Endpoint | Description |
|---|---|
| `GET /api/health` | Service status, engine count, KG summary |
| `POST /api/genome/analyze` | Variant annotation, VCF parsing, conservation, phylogeny |
| `POST /api/protein/analyze` | QC, embeddings, node-disjoint PPI GNN, mutation stability proxy, PDB |
| `POST /api/cellular/simulate` | FBA, FVA, GPR knockouts, GRN inference, ODE dynamics |
| `POST /api/omics/integrate` | Multi-omics PoE-VAE, contrastive retrieval, baselines |
| `POST /api/tissue/analyze` | Spatial GCN vs MLP, Moran's I, niche enrichment, LR pairs |
| `POST /api/design/evaluate` | In-silico candidate generation & developability ranking |
| `POST /api/simulation/run` | Cross-scale mutation-to-phenotype & drug simulation |
| `POST /api/agents/query` | Deterministic LangGraph multi-agent research query |
| `GET /api/kg/subgraph` | Knowledge Graph subgraph extraction |
| `GET /api/registry/models` | Registered model cards |
| `GET /api/registry/datasets` | Registered dataset catalog & checksums |
| `POST /api/jobs/simulation` | Async background simulation job submission |

---

## Documentation
- [PRD](docs/PRD.md) · [SRS](docs/SRS.md) · [Quickstart](docs/user_guides/quickstart.md)
- [Model Cards](docs/models/model_cards.md) · [Dataset Catalog](docs/datasets/dataset_catalog.md)
- [Benchmark Report](docs/benchmarks/benchmark_report.md) · [Changelog](docs/releases/CHANGELOG.md)
- [Research Paper Outline](docs/research/paper_outline.md) · [IP & Patent Notes](docs/research/ip_and_patent_notes.md)
- [System Architecture](architecture/system_architecture.md) · [Engine Architecture](architecture/engine_architecture.md) · [Agent Architecture](architecture/agent_architecture.md)

## License
Apache License 2.0 — see [LICENSE](LICENSE).
