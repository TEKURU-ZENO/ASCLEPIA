"""Unit and scientific validation tests for ASCLEPIA v3.1.0-science upgrades."""

from __future__ import annotations

import numpy as np

from engines.genome_engine.vep import EnsemblVEPClient
from engines.protein_engine.ppi import apply_temperature_scaling, compute_link_metrics, fit_temperature_scaling
from knowledge_graph.builders import build_full_scale_knowledge_graph


def test_temperature_scaling_improves_overconfident_ece() -> None:
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=400)
    # Intentionally overconfident logits (scaled by 6x)
    base_z = (2 * y - 1) * 1.1 + rng.normal(0.0, 1.0, size=400)
    z = base_z * 6.0
    t = fit_temperature_scaling(z[:200], y[:200])
    assert t > 1.5, f"Expected T > 1.5 for overconfident logits, got {t}"
    raw_p = 1.0 / (1.0 + np.exp(-np.clip(z[200:], -40, 40)))
    cal_p = apply_temperature_scaling(z[200:], t)
    m_raw = compute_link_metrics(y[200:], raw_p, seed=42)
    m_cal = compute_link_metrics(y[200:], cal_p, seed=42)
    assert m_cal["ece"] < m_raw["ece"], "Temperature scaling must reduce ECE on overconfident logits"
    assert abs(m_cal["roc_auc"] - m_raw["roc_auc"]) < 1e-4, "Monotonic scaling preserves ROC-AUC"


def test_ensembl_vep_parser_and_offline_fallback(tmp_path) -> None:
    client = EnsemblVEPClient(cache_dir=tmp_path)
    off = client.annotate_hgvs("KRAS:c.35G>A", allow_network=False)
    assert off["offline_fallback"] is True

    sample_vep = [
        {
            "id": "ENST00000311936:c.35G>A",
            "assembly_name": "GRCh38",
            "most_severe_consequence": "missense_variant",
            "transcript_consequences": [
                {"transcript_id": "T_OTHER", "biotype": "protein_coding", "canonical": 0},
                {
                    "gene_symbol": "KRAS",
                    "transcript_id": "ENST00000311936",
                    "biotype": "protein_coding",
                    "mane_select": "NM_004985.5",
                    "canonical": 1,
                    "consequence_terms": ["missense_variant"],
                    "sift_prediction": "deleterious",
                    "polyphen_prediction": "probably_damaging",
                },
            ],
        }
    ]
    parsed = client._parse_response(sample_vep)
    assert parsed["top_transcript"]["transcript_id"] == "ENST00000311936"
    assert parsed["top_transcript"]["is_mane_select"] is True


def test_full_scale_knowledge_graph_builder() -> None:
    kg = build_full_scale_knowledge_graph()
    s = kg.summary()
    assert s["n_nodes"] >= 50
    assert s["n_edges"] >= 80
