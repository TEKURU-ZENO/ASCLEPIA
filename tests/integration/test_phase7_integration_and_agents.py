"""Integration tests for Phase 7 Knowledge Graph, Integration Engine, Pipelines, and LangGraph Agents."""

from __future__ import annotations

import numpy as np

from agents import AsclepiaOrchestrator
from core.schemas.contracts import EngineInput, TransitionStatus
from engines.integration_engine import IntegrationEngine, propagate_uncertainty_mc
from knowledge_graph import RelationType, build_reference_knowledge_graph
from models.integration import CrossScalePredictor
from pipelines import run_drug_response_pipeline, run_mutation_pipeline


def test_knowledge_graph_queries_and_cypher():
    kg = build_reference_knowledge_graph()
    summary = kg.summary()
    assert summary["n_nodes"] >= 25
    assert summary["n_edges"] >= 50
    path = kg.find_path("GENE:KRAS", "DISEASE:luad")
    assert path and path[0] == "GENE:KRAS"
    ppi = kg.neighbors("PROTEIN:P01116", relation=RelationType.INTERACTS_WITH)
    assert len(ppi) >= 2
    cypher = kg.to_cypher()
    assert any("MERGE" in s for s in cypher)


def test_cross_scale_mutation_to_phenotype_and_unsupported_boundary():
    out = run_mutation_pipeline("KRAS", cds_pos=35, ref="G", alt="A", seed=42)
    assert out.status == "ok"
    assert out.results["variant_summary"] == "KRAS c.35G>A (p.G12D)"
    assert "protein" in out.results["scale_outputs"]
    assert "cellular" in out.results["scale_outputs"]
    assert out.results["scale_outputs"]["cellular"]["ode_erk_delta"] > 0.0
    # Organism scale MUST be explicitly marked unsupported
    org_t = [t for t in out.results["transitions"] if t["target_scale"] == "organism"]
    assert org_t and org_t[0]["status"] == TransitionStatus.UNSUPPORTED.value
    assert len(out.results["provenance_dag"]) >= 3


def test_graceful_halt_on_insufficient_evidence():
    out = IntegrationEngine().run(EngineInput(task="mutation_to_phenotype", payload={"gene": "NONEXISTENT_GENE"}))
    assert out.status == "partial_insufficient_evidence"
    assert out.results["halted_at"] == "genome->proteome"
    assert out.results["transitions"][0]["status"] == TransitionStatus.INSUFFICIENT_EVIDENCE.value


def test_drug_simulation_and_uncertainty_and_ablation():
    drug = run_drug_response_pipeline("trametinib")
    assert drug.results["erk_suppression_delta"] < 0.0
    mc = propagate_uncertainty_mc([0.8, 0.7, 0.6], [0.1, 0.1, 0.1], seed=42)
    assert 0.0 <= mc.ci_lower <= mc.mean <= mc.ci_upper <= 1.0

    # Verify independent vs cross-scale predictor comparison
    rng = np.random.default_rng(42)
    g = rng.normal(size=(80, 4))
    p = rng.normal(size=(80, 4))
    c = rng.normal(size=(80, 4))
    y = g[:, 0] * 1.2 + p[:, 1] * 1.1 + c[:, 2] * 1.3 + rng.normal(scale=0.3, size=80)
    rep = CrossScalePredictor().compare_independent_vs_integrated({"genome": g, "protein": p, "cell": c}, y)
    assert rep["integrated_r2"] > rep["best_single_scale_r2"]


def test_langgraph_agent_orchestration_offline():
    orch = AsclepiaOrchestrator()
    rep = orch.run_query("What biological effects might a KRAS variant have in tissue?", seed=42)
    assert rep["intent"] == "mutation_to_phenotype"
    assert rep["in_silico_only"] is True
    assert rep["experimentally_validated"] is False
    agents_run = [step["agent"] for step in rep["execution_log"]]
    assert "PlannerAgent" in agents_run
    assert "DataAgent" in agents_run
    assert "SimulationAgent" in agents_run
    assert "AnalysisAgent" in agents_run

    rep_drug = orch.run_query("Simulate trametinib drug inhibition on MAPK pathway", seed=42)
    assert rep_drug["intent"] == "drug_simulation"
    assert "drug_simulation" in rep_drug["simulation_results"]
