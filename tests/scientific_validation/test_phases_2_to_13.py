"""Validation tests covering Phases 2, 3, 7, 8, 11, and 13."""

from __future__ import annotations

import numpy as np
import torch

from api.services.job_store import SQLiteJobStore
from core.schemas.contracts import EngineInput
from engines.design_engine.esmfold_adapter import ESMFoldEvaluator
from engines.genome_engine.engine import GenomeEvolutionEngine
from engines.organism_engine import simulate_glucose_insulin_inflammation
from models.protein.baselines import (
    DPPIStyleBaseline,
    DScriptStyleBaseline,
    PIPRStyleBaseline,
    TopsyTurvyStyleBaseline,
    compute_network_only_heuristics,
)


def test_published_ppi_baseline_architectures_forward() -> None:
    x = torch.randn(12, 32)
    ei = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.long)
    for cls in (PIPRStyleBaseline, DPPIStyleBaseline, DScriptStyleBaseline, TopsyTurvyStyleBaseline):
        m = cls(32)
        out = m(x, ei)
        assert out.shape == (4,)
        assert torch.isfinite(out).all()
    h = compute_network_only_heuristics(12, np.array([[0, 1], [1, 2], [2, 0]]), np.array([[0, 2], [3, 4]]))
    assert h["common_neighbors"][0] == 1
    assert h["common_neighbors"][1] == 0


def test_genome_engine_vep_runtime_offline_safe() -> None:
    eng = GenomeEvolutionEngine()
    out = eng.run(EngineInput(task="vep_annotate", payload={"hgvs": "ENST00000311936:c.35G>A", "allow_network": False}))
    assert out.task == "vep_annotate"
    assert "source" in out.results


def test_esmfold_evaluator_no_fabrication(tmp_path) -> None:
    ev = ESMFoldEvaluator(cache_path=tmp_path / "missing.json")
    r = ev.evaluate_sequence("ACDEFGHIKLMNPQRSTVWY")
    assert r["mean_plddt"] is None
    assert r["status"] == "unavailable_requires_gpu_esmfold_weights"
    assert r["in_silico_only"] is True and r["experimentally_validated"] is False


def test_sqlite_job_store_persistence_and_cancel(tmp_path) -> None:
    db = tmp_path / "jobs.sqlite"
    store = SQLiteJobStore(db)
    store.upsert({"job_id": "abc123", "kind": "ppi", "status": "queued", "submitted_at": "2026-12-29T00:00:00Z", "result": None, "error": None})
    # Re-open fresh instance simulating server restart!
    store2 = SQLiteJobStore(db)
    j = store2.get("abc123")
    assert j is not None and j["status"] == "queued"
    assert store2.cancel("abc123") is True
    assert store2.get("abc123")["status"] == "cancelled"


def test_organism_bergman_ode_cytokine_resistance() -> None:
    norm = simulate_glucose_insulin_inflammation(cytokine_level=0.0)
    infl = simulate_glucose_insulin_inflammation(cytokine_level=0.8)
    assert norm["extension_experimental"] is True
    assert norm["experimentally_validated"] is False
    assert norm["clinical_use_permitted"] is False
    # Higher cytokine insulin resistance must increase excess glucose AUC!
    assert infl["summary"]["excess_glucose_auc_mg_min_dl"] > norm["summary"]["excess_glucose_auc_mg_min_dl"]
