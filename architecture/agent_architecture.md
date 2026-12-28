# ASCLEPIA Agent Architecture

The agentic layer uses **LangGraph** (`StateGraph`) to orchestrate deterministic tools and engines:

1. **Planner Agent**: Parses natural-language research queries into structured execution plans (deterministic rule-based parser by default; optional LLM hook).
2. **Orchestrator Agent**: Executes the planned DAG, tracks state, and records errors or unsupported steps.
3. **Data Agent**: Queries the Dataset Registry and Biological Knowledge Graph.
4. **Omics Agent**: Invokes Genome, Protein, Multi-Omics, and Spatial Tissue engines.
5. **Simulation Agent**: Invokes Cellular Simulation, Biological Design, and Integration engines.
6. **Analysis Agent**: Aggregates evidence, uncertainty bounds, limitations, and provenance into a structured report.
