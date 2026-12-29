"""Tests for v3.9.0 P0/P1 integrity: registry checkpoint + SHA + strict load, 4-state OGTT route, safe JSONL.gz KG snapshot."""

from __future__ import annotations

import pytest

from core.schemas.contracts import EngineInput
from engines.integration_engine import IntegrationEngine
from engines.protein_engine.calibrated_ppi import CalibratedPPIPredictor
from engines.protein_engine.ppi import _SimpleGraphData
from knowledge_graph.builders import load_kg_snapshot, save_kg_snapshot
from knowledge_graph.graph import BiologicalKnowledgeGraph
from knowledge_graph.schemas.kg_schema import EntityType, KGEdge, KGNode, RelationType


def test_calibrated_ppi_resolves_ppi4_registry_and_strict_loads() -> None:
    pred = CalibratedPPIPredictor()
    assert pred.model_id == "ppi_inductive_head_esm2_650m_ppi4"
    res = pred.predict_pair("P04637", "Q00987")
    if res["status"] == "scored_calibrated_inductive_head":
        assert res["strict_loaded"] is True
        assert "ppi_inductive_head_esm2_650m_ppi4" in (res["checkpoint_path"] or "")
        assert res["checkpoint_sha256"]


def test_calibrated_ppi_fails_explicitly_on_bad_sha256() -> None:
    from pathlib import Path

    ckpt = Path("training/checkpoints/ppi_inductive_head_esm2_650m_ppi4.pt")
    if not ckpt.exists():
        pytest.skip("local ppi4 checkpoint not present")
    pred = CalibratedPPIPredictor(checkpoint_path=ckpt, expected_sha256="0" * 64)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        pred.predict_pair("P04637", "Q00987")


def test_integration_engine_organism_ogtt_uses_four_state_model() -> None:
    eng = IntegrationEngine()
    out = eng.run(EngineInput(task="organism_ogtt", payload={"oral_glucose_dose_mg_dl": 120.0, "cytokine_level": 0.2}))
    assert out.results["model"] == "ogtt_four_state_gut_absorption_ode_v0.2"
    assert out.results["clinical_use_permitted"] is False
    assert out.in_silico_only is True


def test_safe_jsonl_gz_kg_snapshot_has_no_pickle(tmp_path) -> None:
    kg = BiologicalKnowledgeGraph()
    kg.add_node(KGNode(node_id="PROTEIN:A", entity_type=EntityType.PROTEIN, name="A"))
    kg.add_node(KGNode(node_id="PROTEIN:B", entity_type=EntityType.PROTEIN, name="B"))
    kg.add_edge(KGEdge(source_id="PROTEIN:A", target_id="PROTEIN:B", relation=RelationType.INTERACTS_WITH, confidence=0.88, source="BioPlex", source_db="BioPlex", evidence_type="experimental"))
    out_dir = save_kg_snapshot(kg, tmp_path / "snap")
    assert (out_dir / "nodes.jsonl.gz").exists()
    assert (out_dir / "edges.jsonl.gz").exists()
    assert (out_dir / "manifest.json").exists()
    assert not list(out_dir.glob("*.pkl*"))
    loaded = load_kg_snapshot(out_dir)
    assert loaded is not None
    assert loaded.summary()["n_nodes"] == 2
    assert loaded.summary()["n_edges"] == 1


def test_simple_graph_data_fallback() -> None:
    import torch

    g = _SimpleGraphData(torch.randn(4, 8), torch.tensor([[0, 1], [1, 2]], dtype=torch.long))
    assert g.num_nodes == 4
    assert g.num_edges == 2
