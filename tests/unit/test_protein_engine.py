"""Unit & scientific validation tests for Phase 1 Protein Intelligence Engine."""

from __future__ import annotations

import numpy as np
import pytest

from core.exceptions.errors import DataValidationError
from core.schemas.contracts import EngineInput
from engines.protein_engine import ProteinIntelligenceEngine, estimate_mutation_stability_delta
from engines.protein_engine.embeddings import ProteinEmbeddingExtractor, analyze_pdb_text
from engines.protein_engine.sequences import (
    compute_sequence_identity,
    normalize_protein_id,
    validate_sequence,
)

MINIMAL_PDB = """\
ATOM      1  CA  MET A   1       0.000   0.000   0.000  1.00 50.00           C
ATOM      2  CA  THR A   2       3.800   0.000   0.000  1.00 60.00           C
ATOM      3  CA  GLU A   3       5.500   3.400   0.000  1.00 70.00           C
ATOM      4  CA  TYR A   4       3.000   6.000   1.000  1.00 80.00           C
ATOM      5  CA  LYS A   5       0.500   4.000   2.000  1.00 90.00           C
END
"""


def test_normalize_and_validate_sequence():
    assert normalize_protein_id("sp|P04637|P53_HUMAN") == "P04637"
    qc = validate_sequence("MTEYKLVVVGAGGVGKSALTIQ")
    assert qc["length"] == 22
    assert qc["molecular_weight_kda"] > 2.0
    with pytest.raises(DataValidationError):
        validate_sequence("MTEY123!!")


def test_sequence_identity_and_embedding_cache(tmp_path):
    seq1 = "MTEYKLVVVGAGGVGKSALTIQ"
    seq2 = "MTEYKLVVVGADGVGKSALTIQ"
    assert 0.5 < compute_sequence_identity(seq1, seq2) < 1.0
    assert compute_sequence_identity(seq1, seq1) == 1.0

    ext = ProteinEmbeddingExtractor(embedding_dim=64, cache_dir=tmp_path)
    e1 = ext.embed_one(seq1)
    assert e1.shape == (64,)
    assert np.isclose(np.linalg.norm(e1), 1.0, atol=1e-4)
    # Second call reads cache deterministically
    e1_cached = ext.embed_one(seq1)
    assert np.allclose(e1, e1_cached)


def test_kras_g12d_mutation_effect():
    eng = ProteinIntelligenceEngine()
    out = eng.run(
        EngineInput(
            task="mutation_effect",
            payload={"protein_id": "P01116", "position": 12, "alt_aa": "D"},
        )
    )
    assert out.results["ref_aa"] == "G"
    assert out.results["alt_aa"] == "D"
    assert out.results["ddg_proxy_kcal_mol"] > 1.0
    assert out.results["effect_class"] in {"moderately_perturbing", "strongly_perturbing"}
    assert out.in_silico_only is True
    assert out.experimentally_validated is False


def test_synonymous_mutation_zero_ddg():
    res = estimate_mutation_stability_delta("MTEYKLVVVGAGGVG", 12, "G")
    assert res["ddg_proxy_kcal_mol"] == 0.0
    assert res["effect_class"] == "neutral_synonymous"


def test_pdb_structure_analysis():
    stats = analyze_pdb_text(MINIMAL_PDB, contact_cutoff_angstrom=8.0)
    assert stats["n_residues"] == 5
    assert stats["radius_of_gyration"] > 0.0
    assert stats["mean_bfactor"] == 70.0
    assert stats["n_contacts"] > 0


def test_ppi_graphsage_and_gat_node_disjoint_eval():
    eng = ProteinIntelligenceEngine()
    for arch in ("graphsage", "gat"):
        out = eng.run(
            EngineInput(
                task="ppi_train_eval",
                payload={"architecture": arch, "epochs": 25, "hidden_dim": 32},
                seed=42,
            )
        )
        assert out.results["split_strategy"] == "node_disjoint"
        assert 0.0 <= out.results["gnn_metrics"]["roc_auc"] <= 1.0
        assert "baseline_cosine_metrics" in out.results
        assert out.results["graph_summary"]["n_nodes"] == 16
        assert len(out.results["gnn_metrics"]["roc_auc_ci95"]) == 2
