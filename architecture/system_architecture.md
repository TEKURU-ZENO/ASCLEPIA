# ASCLEPIA System Architecture

ASCLEPIA (Adaptive System for Cellular & Life-scale Engineering and Intelligent Analysis) is organized into **three innovation layers**:

1. **Layer 1 — Biological Intelligence (Engines 01–06)**:
   - Engine 01: Genome & Evolution (`engines/genome_engine`)
   - Engine 02: Protein Intelligence (`engines/protein_engine`)
   - Engine 03: Cellular Simulation (`engines/cellular_engine`)
   - Engine 04: Multi-Omics Intelligence (`engines/multiomics_engine`)
   - Engine 05: Spatial Tissue Modeling (`engines/tissue_engine`)
   - Engine 06: Biological Design (`engines/design_engine`)
2. **Layer 2 — Cross-Scale Intelligence**:
   - Biological Knowledge Graph (`knowledge_graph/`)
   - Engine 07: System Integration & Simulation (`engines/integration_engine`)
   - Uncertainty propagation, provenance DAGs, and explicit `UNSUPPORTED` / `INSUFFICIENT_EVIDENCE` handling
3. **Layer 3 — Autonomous Scientific Intelligence**:
   - Deterministic LangGraph agent workflows (`agents/`)
   - FastAPI service layer (`api/`) and React/TypeScript Research Console (`frontend/`)

## Key Architectural Rule
Build deterministic engine APIs first, then layer agent orchestration on top. Every scientific computation executes reproducibly without requiring an LLM.
