"""Deterministic stateful LangGraph multi-agent orchestration for ASCLEPIA.

Works 100% reproducibly without an external LLM API key. The agents strictly
coordinate deterministic biological engines, the Knowledge Graph, and explicit
evidence/uncertainty reporting — they never invent biological facts.
"""

from __future__ import annotations

import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from core.schemas.contracts import EngineInput
from engines.cellular_engine import CellularSimulationEngine
from engines.design_engine import BiologicalDesignEngine
from engines.genome_engine import GenomeEvolutionEngine
from engines.integration_engine import IntegrationEngine
from engines.multiomics_engine import MultiOmicsEngine
from engines.protein_engine import ProteinIntelligenceEngine
from engines.tissue_engine import SpatialTissueEngine
from knowledge_graph import build_reference_knowledge_graph


class AsclepiaAgentState(TypedDict, total=False):
    query: str
    seed: int
    plan: dict[str, Any]
    data_context: dict[str, Any]
    omics_results: dict[str, Any]
    simulation_results: dict[str, Any]
    execution_log: list[dict[str, Any]]
    final_report: dict[str, Any]


KNOWN_GENES = ("KRAS", "TP53", "BRAF", "EGFR", "PIK3CA", "PTEN", "AKT1", "MTOR", "BRCA1", "RAD51", "MDM2", "MAP2K1", "MAPK1", "GRB2", "CDKN1A", "CDK2")
KNOWN_DRUGS = ("trametinib", "sotorasib", "osimertinib", "vemurafenib", "everolimus")


def _load_dynamic_gene_vocab() -> set[str]:
    """Dynamically expand recognized genes from live KG and local UniProt/Ensembl files."""
    vocab = set(KNOWN_GENES)
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    for fn, key, sym_key in (
        (root / "data" / "raw" / "real_world" / "uniprot_human_expanded.json", "proteins", "gene_symbol"),
        (root / "data" / "raw" / "real_world" / "uniprot_human_ppi2.json", "proteins", "gene_symbol"),
    ):
        if fn.exists():
            try:
                data = __import__("json").loads(fn.read_text(encoding="utf-8"))
                for row in data.get(key, []):
                    s = row.get(sym_key)
                    if s:
                        vocab.add(str(s).upper())
            except Exception:
                pass
    cds_fn = root / "data" / "raw" / "real_world" / "ensembl_human_cds.json"
    if cds_fn.exists():
        try:
            data = __import__("json").loads(cds_fn.read_text(encoding="utf-8"))
            vocab.update(str(k).upper() for k in data.get("transcripts", {}).keys())
        except Exception:
            pass
    return vocab


class ConfigurableLLMPlanner:
    """Optional OpenAI-compatible structured-JSON planner (env-keyed via ASCLEPIA_LLM_API_KEY).

    Validates every returned intent and entity against the live KG/vocabulary and falls
    back cleanly to deterministic routing on missing key, network error, or invalid JSON.
    """

    VALID_INTENTS = {
        "mutation_to_phenotype",
        "drug_simulation",
        "biological_design",
        "spatial_tissue",
        "multiomics_integration",
        "cellular_perturbation",
    }

    def __init__(self, model_name: str | None = None, base_url: str | None = None) -> None:
        import os

        self.api_key = os.getenv("ASCLEPIA_LLM_API_KEY", "")
        self.model_name = model_name or os.getenv("ASCLEPIA_LLM_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.getenv("ASCLEPIA_LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.enabled = bool(self.api_key)

    def plan(self, query: str, allowed_genes: set[str]) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        import json as _json
        import urllib.request as _req

        sys_prompt = (
            "Return ONLY valid JSON with keys: intent (one of "
            + ", ".join(sorted(self.VALID_INTENTS))
            + "), gene (uppercase symbol or null), drug (lowercase or null). Never invent entities."
        )
        body = _json.dumps(
            {
                "model": self.model_name,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": query}],
            }
        ).encode("utf-8")
        try:
            r = _req.Request(
                f"{self.base_url}/chat/completions",
                data=body,
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            with _req.urlopen(r, timeout=15) as resp:
                data = _json.loads(resp.read().decode("utf-8"))
            parsed = _json.loads(data["choices"][0]["message"]["content"])
            intent = parsed.get("intent")
            gene = parsed.get("gene")
            drug = parsed.get("drug")
            if intent not in self.VALID_INTENTS:
                return None
            if gene is not None and str(gene).upper() not in allowed_genes:
                return None  # Reject hallucinated gene symbol!
            if drug is not None and str(drug).lower() not in KNOWN_DRUGS:
                return None  # Reject hallucinated drug!
            return {"intent": intent, "gene": str(gene).upper() if gene else None, "drug": str(drug).lower() if drug else None}
        except Exception:
            return None


DeterministicLLMPlannerStub = ConfigurableLLMPlanner


def planner_node(state: AsclepiaAgentState) -> AsclepiaAgentState:
    """Planner Agent: deterministically decompose natural language research query."""
    q = state["query"]
    ql = q.lower()
    vocab = _load_dynamic_gene_vocab()
    tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9-]{1,12}\b", q)
    # Prefer exact KNOWN_GENES first, then dynamic UniProt/Ensembl vocabulary
    stop = {"THE", "AND", "FOR", "WITH", "THIS", "WHAT", "THAT", "HOW", "DNA", "RNA", "PPI", "FBA", "ODE", "IN", "OF", "ON", "TO", "BY", "IS", "ARE", "RUN", "MAP", "ALL", "AT", "AS"}
    detected_gene = next((g for g in KNOWN_GENES if re.search(rf"\b{g}\b", q, re.I)), None)
    if not detected_gene:
        detected_gene = next((t.upper() for t in tokens if t.upper() in vocab and t.upper() not in stop and t.isupper()), None)
    detected_drug = next((d for d in KNOWN_DRUGS if d in ql), None)

    if any(k in ql for k in ("design", "generate candidate", "optimize sequence", "antibody")):
        intent = "biological_design"
        steps = ["data_agent", "simulation_agent", "analysis_agent"]
    elif any(k in ql for k in ("drug", "inhibitor", "treat")) or detected_drug:
        intent = "drug_simulation"
        steps = ["data_agent", "simulation_agent", "analysis_agent"]
    elif any(k in ql for k in ("variant", "mutation", "downstream")):
        intent = "mutation_to_phenotype"
        steps = ["data_agent", "omics_agent", "simulation_agent", "analysis_agent"]
    elif any(k in ql for k in ("spatial", "tissue", "visium", "niche", "tumor microenvironment")):
        intent = "spatial_tissue"
        steps = ["data_agent", "omics_agent", "analysis_agent"]
    elif any(k in ql for k in ("multi-omics", "multiomics", "fusion", "modal")):
        intent = "multiomics_integration"
        steps = ["data_agent", "omics_agent", "analysis_agent"]
    elif any(k in ql for k in ("knockout", "fba", "metabolic", "flux")):
        intent = "cellular_perturbation"
        steps = ["data_agent", "simulation_agent", "analysis_agent"]
    else:
        intent = "mutation_to_phenotype"
        steps = ["data_agent", "omics_agent", "simulation_agent", "analysis_agent"]

    # Check if user explicitly asks for an unknown/custom gene symbol (never silently fall back to KRAS/trametinib!)
    if not detected_gene:
        m = re.search(r"\b(?:variant|mutation|gene|knockout)\s+(?:in\s+)?([A-Z][A-Z0-9]{2,9})\b", q)
        if m and m.group(1).upper() not in {"THE", "AND", "FOR", "WITH", "THIS", "WHAT", "THAT", "HOW", "DNA", "RNA", "PPI", "FBA", "ODE"}:
            detected_gene = m.group(1).upper()

    unresolved_entity = False
    if intent == "drug_simulation" and not detected_drug:
        unresolved_entity = True
    elif intent in {"mutation_to_phenotype", "cellular_perturbation"} and not detected_gene:
        unresolved_entity = True

    plan = {
        "intent": intent,
        "gene": detected_gene,
        "drug": detected_drug,
        "unresolved_entity": unresolved_entity,
        "include_tissue": "tissue" in ql or "spatial" in ql,
        "include_multiomics": "omics" in ql,
        "steps": ["analysis_agent"] if unresolved_entity else steps,
    }
    log = list(state.get("execution_log", []))
    log.append({"agent": "PlannerAgent", "action": "decompose_query", "plan": plan})
    return {"plan": plan, "execution_log": log}


def build_asclepia_agent_graph() -> Any:
    """Compile the stateful LangGraph workflow coordinating all six specialized agents."""
    kg = build_reference_knowledge_graph()
    genome_eng = GenomeEvolutionEngine()
    protein_eng = ProteinIntelligenceEngine()
    cellular_eng = CellularSimulationEngine()
    multiomics_eng = MultiOmicsEngine()
    tissue_eng = SpatialTissueEngine()
    design_eng = BiologicalDesignEngine()
    integration_eng = IntegrationEngine(
        kg=kg,
        genome_engine=genome_eng,
        protein_engine=protein_eng,
        cellular_engine=cellular_eng,
        multiomics_engine=multiomics_eng,
        tissue_engine=tissue_eng,
    )

    def data_agent(state: AsclepiaAgentState) -> AsclepiaAgentState:
        plan = state["plan"]
        if plan.get("unresolved_entity"):
            log = list(state.get("execution_log", []))
            log.append({"agent": "DataAgent", "action": "skipped_unresolved_entity"})
            return {"data_context": {"status": "unresolved_entity", "kg_neighbors": []}, "execution_log": log}
        gene = plan["gene"] or ""
        sub = kg.subgraph(f"GENE:{gene}", depth=1) if gene else {"nodes": [], "edges": []}
        ctx = {
            "kg_summary": kg.summary(),
            "gene_subgraph_nodes": len(sub["nodes"]),
            "gene_subgraph_edges": len(sub["edges"]),
            "kg_neighbors": [
                {"node_id": n["node_id"], "relation": n["relation"], "name": n["node"].get("name")}
                for n in (kg.neighbors(f"GENE:{gene}") if gene else [])
            ],
        }
        log = list(state.get("execution_log", []))
        log.append({"agent": "DataAgent", "action": "kg_retrieve", "entity": f"GENE:{gene}", "n_neighbors": len(ctx["kg_neighbors"])})
        return {"data_context": ctx, "execution_log": log}

    def omics_agent(state: AsclepiaAgentState) -> AsclepiaAgentState:
        plan = state["plan"]
        seed = int(state.get("seed", 42))
        intent = plan["intent"]
        out_map: dict[str, Any] = {}
        log = list(state.get("execution_log", []))

        if intent == "spatial_tissue":
            tout = tissue_eng.run(EngineInput(task="analyze", payload={"grid_size": 8, "epochs": 40}, seed=seed))
            out_map["tissue"] = {k: v for k, v in tout.results.items() if k != "spots"}
            log.append({"agent": "OmicsAgent", "engine": "tissue_engine", "status": tout.status})
        elif intent == "multiomics_integration":
            mout = multiomics_eng.run(EngineInput(task="integrate", payload={"n_samples": 90, "epochs": 40}, seed=seed))
            out_map["multiomics"] = {k: v for k, v in mout.results.items() if k != "latent_projection_2d"}
            log.append({"agent": "OmicsAgent", "engine": "multiomics_engine", "status": mout.status})
        else:
            gene = plan["gene"]
            if gene in {"KRAS", "TP53", "BRAF"}:
                gout = genome_eng.run(EngineInput(task="annotate_variant", payload={"gene": gene}, seed=seed))
                out_map["genome"] = {k: v for k, v in gout.results.items() if k not in {"wt_protein_seq", "alt_protein_seq"}}
                log.append({"agent": "OmicsAgent", "engine": "genome_engine", "status": gout.status})
            pout = protein_eng.run(EngineInput(task="analyze", payload={"protein_id": gene}, seed=seed)) if gene in KNOWN_GENES else None
            if pout is not None:
                out_map["protein"] = pout.results
                log.append({"agent": "OmicsAgent", "engine": "protein_engine", "status": pout.status})
        return {"omics_results": out_map, "execution_log": log}

    def simulation_agent(state: AsclepiaAgentState) -> AsclepiaAgentState:
        plan = state["plan"]
        seed = int(state.get("seed", 42))
        intent = plan["intent"]
        log = list(state.get("execution_log", []))
        sim_out: dict[str, Any] = {}

        if intent == "biological_design":
            dout = design_eng.run(EngineInput(task="generate_candidates", payload={"n_candidates": 4, "generations": 6}, seed=seed))
            sim_out["design"] = dout.model_dump()
            log.append({"agent": "SimulationAgent", "engine": "design_engine", "status": dout.status})
        elif intent == "drug_simulation":
            drout = integration_eng.run(EngineInput(task="drug_simulation", payload={"drug": plan["drug"]}, seed=seed))
            sim_out["drug_simulation"] = drout.model_dump()
            log.append({"agent": "SimulationAgent", "engine": "integration_engine.drug", "status": drout.status})
        elif intent == "cellular_perturbation":
            ko = [plan["gene"]] if plan["gene"] in cellular_eng.model.genes else ["HK1", "HK2"]
            cout = cellular_eng.run(EngineInput(task="gene_knockout", payload={"knockout_genes": ko}, seed=seed))
            sim_out["cellular"] = cout.model_dump()
            log.append({"agent": "SimulationAgent", "engine": "cellular_engine.knockout", "status": cout.status})
        else:
            iout = integration_eng.run(
                EngineInput(
                    task="mutation_to_phenotype",
                    payload={
                        "gene": plan["gene"],
                        "include_tissue": plan["include_tissue"],
                        "include_multiomics": plan["include_multiomics"],
                    },
                    seed=seed,
                )
            )
            sim_out["cross_scale"] = iout.model_dump()
            log.append({"agent": "SimulationAgent", "engine": "integration_engine", "status": iout.status})
        return {"simulation_results": sim_out, "execution_log": log}

    def analysis_agent(state: AsclepiaAgentState) -> AsclepiaAgentState:
        plan = state["plan"]
        sim = state.get("simulation_results", {})
        omics = state.get("omics_results", {})
        data_ctx = state.get("data_context", {})
        warnings: list[str] = []
        transitions: list[dict[str, Any]] = []
        uncertainty: dict[str, Any] | None = None

        for v in sim.values():
            if isinstance(v, dict):
                warnings.extend(v.get("warnings", []))
                res = v.get("results", {})
                if isinstance(res, dict) and "transitions" in res:
                    transitions = res["transitions"]
                if v.get("uncertainty"):
                    uncertainty = v["uncertainty"]

        if plan.get("unresolved_entity"):
            report = {
                "query": state["query"],
                "intent": plan["intent"],
                "status": "INSUFFICIENT_EVIDENCE",
                "executive_summary": (
                    f"Unable to resolve a supported gene or drug entity for intent '{plan['intent']}'. "
                    "ASCLEPIA refuses to silently substitute a default entity (e.g., KRAS or trametinib). "
                    "Please specify a supported gene or drug identifier."
                ),
                "plan": plan,
                "knowledge_graph_context": data_ctx,
                "omics_results": omics,
                "simulation_results": sim,
                "scale_transitions": [],
                "uncertainty": None,
                "warnings_and_limitations": ["Unresolved entity — clarification required."],
                "in_silico_only": True,
                "experimentally_validated": False,
                "execution_log": list(state.get("execution_log", [])) + [{"agent": "AnalysisAgent", "action": "refuse_unresolved_entity"}],
            }
            return {"final_report": report, "execution_log": report["execution_log"]}

        summary_lines = [
            f"Intent: {plan['intent']} (entity={plan['gene'] if plan['intent'] != 'drug_simulation' else plan['drug']}).",
            f"Knowledge Graph retrieved {len(data_ctx.get('kg_neighbors', []))} immediate relationships.",
        ]
        if "cross_scale" in sim:
            cs = sim["cross_scale"]["results"]
            if cs.get("variant_summary"):
                summary_lines.append(f"Variant analyzed: {cs['variant_summary']}.")
            if cs.get("halted_at"):
                summary_lines.append(f"Pipeline halted explicitly at {cs['halted_at']} due to insufficient evidence.")
            elif cs.get("propagated_impact_score") is not None:
                summary_lines.append(f"Propagated multi-scale impact score: {cs['propagated_impact_score']}.")

        # Pre-report scientific validation gate: downgrade synthetic/in-silico outputs explicitly
        from core.evidence.policies import classify_dataset_flags, enforce_non_promotion
        from core.schemas.contracts import EvidenceLevel, EvidenceRecord

        any_synth = any(
            isinstance(v, dict) and (v.get("is_synthetic") or "synthetic" in str(v.get("warnings", "")).lower())
            for v in list(sim.values()) + list(omics.values())
        )
        raw_records = [
            EvidenceRecord(
                source="agents.analysis_agent",
                evidence_level=EvidenceLevel.MODEL_PREDICTION,
                description=f"Synthesized {plan['intent']} report across {len(data_ctx.get('kg_neighbors', []))} KG links.",
            )
        ]
        checked_records = enforce_non_promotion(raw_records, uses_synthetic=any_synth, uses_fixture=False)
        policy_check = {
            "data_classification": classify_dataset_flags(is_synthetic=any_synth, is_fixture=False),
            "n_records_checked": len(checked_records),
            "evidence_levels": [r.evidence_level.value for r in checked_records],
            "non_promotion_enforced": True,
        }

        report = {
            "query": state["query"],
            "intent": plan["intent"],
            "executive_summary": " ".join(summary_lines),
            "plan": plan,
            "planner_mode": "deterministic_offline",
            "knowledge_graph_context": data_ctx,
            "omics_results": omics,
            "simulation_results": sim,
            "scale_transitions": transitions,
            "uncertainty": uncertainty,
            "evidence_policy": policy_check,
            "warnings_and_limitations": sorted(set(warnings)),
            "in_silico_only": True,
            "experimentally_validated": False,
            "execution_log": list(state.get("execution_log", [])) + [{"agent": "AnalysisAgent", "action": "synthesize_report", "validation_gate": "passed"}],
        }
        return {"final_report": report, "execution_log": report["execution_log"]}

    def route_after_data(state: AsclepiaAgentState) -> str:
        steps = state["plan"]["steps"]
        return "omics_agent" if "omics_agent" in steps else "simulation_agent"

    def route_after_omics(state: AsclepiaAgentState) -> str:
        steps = state["plan"]["steps"]
        return "simulation_agent" if "simulation_agent" in steps else "analysis_agent"

    graph = StateGraph(AsclepiaAgentState)
    graph.add_node("planner_agent", planner_node)
    graph.add_node("data_agent", data_agent)
    graph.add_node("omics_agent", omics_agent)
    graph.add_node("simulation_agent", simulation_agent)
    graph.add_node("analysis_agent", analysis_agent)

    graph.add_edge(START, "planner_agent")
    graph.add_edge("planner_agent", "data_agent")
    graph.add_conditional_edges("data_agent", route_after_data, {"omics_agent": "omics_agent", "simulation_agent": "simulation_agent"})
    graph.add_conditional_edges("omics_agent", route_after_omics, {"simulation_agent": "simulation_agent", "analysis_agent": "analysis_agent"})
    graph.add_edge("simulation_agent", "analysis_agent")
    graph.add_edge("analysis_agent", END)
    return graph.compile()


class AsclepiaOrchestrator:
    """High-level wrapper around the compiled LangGraph agent workflow."""

    def __init__(self) -> None:
        from agents.critic import ScientificCriticAgent
        from agents.literature import LiteratureIntelligenceClient

        self._app = build_asclepia_agent_graph()
        self._critic = ScientificCriticAgent()
        self._literature = LiteratureIntelligenceClient()

    def run_query(self, query: str, *, seed: int = 42, allow_literature_network: bool = False) -> dict[str, Any]:
        from agents.experiment_designer import design_computational_experiment

        state = self._app.invoke({"query": query, "seed": seed, "execution_log": []})
        report = dict(state["final_report"])
        intent = str(report.get("intent", "variant_effect"))
        task_map = {"ppi_prediction": "ppi", "multiomics_integration": "multiomics"}
        report["experiment_design"] = design_computational_experiment(
            objective=query,
            task_type=task_map.get(intent, "variant_effect"),
            seed=seed,
        )
        report["literature"] = self._literature.search(
            query, source="openalex", limit=3, allow_network=allow_literature_network
        )
        report["critic_audit"] = self._critic.critique(report).model_dump()
        return report
