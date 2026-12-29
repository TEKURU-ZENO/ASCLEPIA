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


def test_cooperative_job_cancel_never_overwrites_status(tmp_path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from datetime import datetime, timezone
    from uuid import uuid4

    from api.services.platform import AsclepiaService

    svc = AsclepiaService.__new__(AsclepiaService)
    svc.job_store = SQLiteJobStore(tmp_path / "jobs.sqlite")
    svc._jobs = {}
    svc._cancel_events = {}
    svc._job_callables = {}
    svc._executor = ThreadPoolExecutor(max_workers=1)
    started = threading.Event()
    release = threading.Event()

    def _slow() -> dict[str, bool]:
        started.set()
        release.wait(timeout=3.0)
        return {"ok": True}

    rec = svc.submit_job("slow_sim", _slow)
    assert started.wait(timeout=2.0)
    assert svc.cancel_job(rec["job_id"]) is True
    assert svc._cancel_events[rec["job_id"]].is_set() is True
    release.set()
    svc._executor.shutdown(wait=True)
    # Must remain cancelled — worker must NOT overwrite back to completed!
    assert svc.get_job(rec["job_id"])["status"] == "cancelled"
    assert svc.job_store.get(rec["job_id"])["status"] == "cancelled"


def test_setup_data_verify_exits_nonzero_on_missing(tmp_path, monkeypatch) -> None:
    import json
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    reg_file = tmp_path / "datasets.json"
    reg_file.write_text(json.dumps({
        "missing_ds": {
            "path": "data/raw/definitely_does_not_exist_v37.json",
            "checksum_sha256": "0" * 64,
            "is_synthetic": False,
            "is_fixture": False,
        }
    }), encoding="utf-8")
    # Import and override REG_PATH inside a clean subprocess invocation
    code = (
        f"import pathlib, sys; sys.path.insert(0, {str(root)!r}); "
        f"import scripts.setup_data as sd; sd.REG_PATH = pathlib.Path({str(reg_file)!r}); "
        "sys.argv = ['setup_data.py', '--verify']; sd.main()"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 1
    assert "missing=1" in proc.stdout
