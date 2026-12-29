"""Tests for v4.3.0 Scientific Intelligence: Literature client, Experiment Designer, Scientific Memory."""

from __future__ import annotations

from agents.experiment_designer import design_computational_experiment, estimate_two_sample_n
from agents.literature import LiteratureIntelligenceClient
from core.memory.scientific_memory import ScientificMemory


def test_literature_client_never_fabricates_offline() -> None:
    client = LiteratureIntelligenceClient()
    res = client.search("KRAS G12D MAPK", source="openalex", allow_network=False)
    assert res["status"] == "offline_network_disabled"
    assert res["papers"] == []


def test_experiment_designer_power_and_controls() -> None:
    n = estimate_two_sample_n(0.5, alpha=0.05, power=0.80)
    assert 60 <= n <= 70
    spec = design_computational_experiment(objective="Test PPI calibration", task_type="ppi", expected_effect_size_d=0.5)
    assert "exact_degree_matched_negatives" in spec["negative_controls"]
    assert spec["reproducibility_config"]["require_clean_git"] is True


def test_scientific_memory_detects_contradictions(tmp_path) -> None:
    mem = ScientificMemory(tmp_path / "mem.sqlite")
    mem.record(claim_id="c1", entity="TP53", statement="TP53 interacts with MDM2 (BioPlex)", polarity="positive")
    mem.record(claim_id="c2", entity="TP53", statement="TP53 interaction absent in assay X", polarity="negative")
    s = mem.summary()
    assert s["total_claims"] == 2
    assert s["n_contradictions"] == 1
    assert s["contradictions"][0]["entity"] == "TP53"
