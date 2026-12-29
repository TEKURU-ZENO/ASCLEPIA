"""Unit tests for v3.8.0 production wiring: LLR scorer, calibrated PPI, ElasticNet fusion, 4-state ODE, KG snapshot."""

from __future__ import annotations

import numpy as np

from core.schemas.contracts import EngineInput
from engines.genome_engine import GenomeEvolutionEngine
from engines.integration_engine import IntegrationEngine
from engines.organism_engine.physiology import simulate_ogtt_four_state
from engines.protein_engine import ProteinIntelligenceEngine
from knowledge_graph.builders import load_kg_snapshot, save_kg_snapshot
from knowledge_graph.graph import BiologicalKnowledgeGraph
from knowledge_graph.schemas.kg_schema import EntityType, KGEdge, KGNode, RelationType


def test_genome_engine_llr_synonymous_and_contract() -> None:
    eng = GenomeEvolutionEngine()
    out = eng.run(
        EngineInput(
            task="score_missense_llr",
            payload={"wt_protein_seq": "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRK", "position": 12, "alt_aa": "G"},
        )
    )
    assert out.results["status"] == "synonymous_zero_llr"
    assert out.results["llr"] == 0.0
    assert out.in_silico_only is True
    assert out.experimentally_validated is False


def test_protein_engine_calibrated_ppi_contract() -> None:
    eng = ProteinIntelligenceEngine()
    out = eng.run(
        EngineInput(
            task="predict_ppi_calibrated",
            payload={"protein_a": "P04637", "protein_b": "Q00987"},
        )
    )
    assert out.results["protein_a"] == "P04637"
    assert out.results["protein_b"] == "Q00987"
    assert out.results["in_silico_only"] is True
    assert out.results["experimentally_validated"] is False


def test_integration_engine_elasticnet_fusion_task() -> None:
    rng = np.random.default_rng(42)
    cna = rng.normal(size=(80, 10)).astype(np.float32)
    mrna = rng.normal(size=(80, 10)).astype(np.float32)
    y = (0.8 * mrna[:, :2] + 0.3 * cna[:, :2] + 0.1 * rng.normal(size=(80, 2))).astype(np.float32)
    eng = IntegrationEngine()
    out = eng.run(
        EngineInput(
            task="elasticnet_fusion",
            payload={
                "cna_train": cna[:60].tolist(),
                "mrna_train": mrna[:60].tolist(),
                "target_train": y[:60].tolist(),
                "cna_test": cna[60:].tolist(),
                "mrna_test": mrna[60:].tolist(),
                "target_test": y[60:].tolist(),
            },
        )
    )
    assert out.results["model"] == "sparse_elasticnet_cna_mrna_fusion"
    assert out.results["mean_r2"] > 0.5
    assert out.experimentally_validated is False


def test_four_state_ogtt_ode_and_safety_flags() -> None:
    res = simulate_ogtt_four_state(oral_glucose_dose_mg_dl=120.0, cytokine_level=0.0)
    res_inf = simulate_ogtt_four_state(oral_glucose_dose_mg_dl=120.0, cytokine_level=0.8)
    assert res["clinical_use_permitted"] is False
    assert res["extension_experimental"] is True
    assert res["summary"]["peak_glucose_mg_dl"] > 100.0
    assert res_inf["summary"]["excess_glucose_auc_mg_min_dl"] > res["summary"]["excess_glucose_auc_mg_min_dl"]


def test_kg_snapshot_roundtrip(tmp_path) -> None:
    kg = BiologicalKnowledgeGraph()
    kg.add_node(KGNode(node_id="PROTEIN:A", entity_type=EntityType.PROTEIN, name="A"))
    kg.add_node(KGNode(node_id="PROTEIN:B", entity_type=EntityType.PROTEIN, name="B"))
    kg.add_edge(KGEdge(source_id="PROTEIN:A", target_id="PROTEIN:B", relation=RelationType.INTERACTS_WITH, confidence=0.9, source="BioPlex", source_db="BioPlex", evidence_type="experimental"))
    snap = save_kg_snapshot(kg, tmp_path / "kg_snap.pkl.gz")
    loaded = load_kg_snapshot(snap)
    assert loaded is not None
    assert loaded.summary()["n_nodes"] == 2
    assert loaded.summary()["n_edges"] == 1
