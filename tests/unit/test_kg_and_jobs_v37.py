"""Unit tests for v3.7 P0/P3/P6 upgrades: KG contradiction resolution, cooperative jobs, LLM guard, setup_data."""

from __future__ import annotations

import threading
import time

from agents.orchestrator import ConfigurableLLMPlanner
from api.services.job_store import SQLiteJobStore
from knowledge_graph.graph import BiologicalKnowledgeGraph
from knowledge_graph.schemas.kg_schema import EntityType, KGEdge, KGNode, RelationType


def test_kg_resolve_contradictions_preserves_history() -> None:
    kg = BiologicalKnowledgeGraph()
    kg.add_node(KGNode(node_id="PROTEIN:A", entity_type=EntityType.PROTEIN, name="A"))
    kg.add_node(KGNode(node_id="PROTEIN:B", entity_type=EntityType.PROTEIN, name="B"))
    kg.add_edge(KGEdge(source_id="PROTEIN:A", target_id="PROTEIN:B", relation=RelationType.INTERACTS_WITH, confidence=0.95, source="SYNTH", source_db="SYNTH", evidence_type="synthetic", is_synthetic=True))
    kg.add_edge(KGEdge(source_id="PROTEIN:A", target_id="PROTEIN:B", relation=RelationType.INTERACTS_WITH, confidence=0.65, source="STRING", source_db="STRING", evidence_type="functional_association"))
    kg.add_edge(KGEdge(source_id="PROTEIN:A", target_id="PROTEIN:B", relation=RelationType.INTERACTS_WITH, confidence=0.82, source="BioPlex", source_db="BioPlex", evidence_type="experimental", tissue_context="HEK293T"))

    assert len(kg.detect_contradictions()) == 1
    res = kg.resolve_contradictions()
    assert len(res) == 1
    # Experimental BioPlex MUST win over synthetic (even though synthetic had higher raw confidence!)
    assert res[0]["winning_source"] == "BioPlex"
    assert res[0]["winning_evidence_type"] == "experimental"
    assert len(res[0]["evidence_history"]) == 3
    assert kg.graph.edges["PROTEIN:A", "PROTEIN:B", "INTERACTS_WITH:BioPlex"]["is_resolved_primary"] is True
    assert kg.graph.edges["PROTEIN:A", "PROTEIN:B", "INTERACTS_WITH:SYNTH"]["is_resolved_primary"] is False


def test_sqlite_job_store_restart_recovery(tmp_path) -> None:
    db = tmp_path / "jobs.sqlite"
    s1 = SQLiteJobStore(db)
    s1.upsert({"job_id": "j1", "kind": "sim", "status": "running", "submitted_at": "2026-12-29T00:00:00Z", "result": None, "error": None})
    s1.upsert({"job_id": "j2", "kind": "sim", "status": "completed", "submitted_at": "2026-12-29T00:00:00Z", "result": {"ok": True}, "error": None})
    n_rec = s1.recover_orphaned_jobs()
    assert n_rec == 1
    assert s1.get("j1")["status"] == "interrupted"
    assert s1.get("j2")["status"] == "completed"


def test_configurable_llm_planner_offline_fallback() -> None:
    import os

    prev = os.environ.pop("ASCLEPIA_LLM_API_KEY", None)
    try:
        planner = ConfigurableLLMPlanner()
        assert planner.enabled is False
        assert planner.plan("Analyze KRAS", {"KRAS"}) is None
    finally:
        if prev is not None:
            os.environ["ASCLEPIA_LLM_API_KEY"] = prev
