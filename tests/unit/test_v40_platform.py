"""Unit tests for ASCLEPIA v4.0.0: assay-aware PPI, pathway ODEs, LOMO fusion, Flagship 2, Design v4, 5-state ODE, Critic."""

from __future__ import annotations

import numpy as np

from agents.critic import HypothesisRecord, ScientificCriticAgent
from engines.cellular_engine.pathways_v4 import (
    simulate_cell_cycle_g1s,
    simulate_p53_dna_damage,
    simulate_pi3k_akt_pathway,
)
from engines.design_engine.evaluators_v4 import evaluate_design_multi_objective
from engines.multiomics_engine.fusion_v4 import fit_eval_lomo_fusion
from engines.organism_engine.physiology import simulate_ogtt_five_state_hepatic
from engines.protein_engine.assay_aware import AssayAwarePPICalibrator
from pipelines.flagship_tme import run_flagship_tme


def test_assay_aware_ppi_calibrator() -> None:
    rng = np.random.default_rng(42)
    logits = rng.normal(size=200)
    y = (logits + rng.normal(scale=0.35, size=200) > 0.2).astype(np.int32)
    cal = AssayAwarePPICalibrator()
    params = cal.fit_assay("BioPlex_293T_APMS", logits, y)
    assert params["n_samples"] == 200.0
    p_cal = cal.predict_probability("BioPlex_293T_APMS", 1.5)
    p_unc = cal.predict_probability("Unknown_Assay", 1.5)
    assert p_cal["calibrated"] is True and 0.5 < p_cal["probability"] <= 1.0
    assert p_unc["calibrated"] is False


def test_v4_pathway_ode_templates() -> None:
    assert 0.0 < simulate_pi3k_akt_pathway()["steady_state"]["AKT_active"] <= 1.0
    assert simulate_p53_dna_damage()["peak_p53"] > 0.1
    assert isinstance(simulate_cell_cycle_g1s()["g1_s_committed"], bool)


def test_lomo_fusion_and_flagship_2() -> None:
    rng = np.random.default_rng(42)
    m1 = rng.normal(size=(80, 6)).astype(np.float32)
    m2 = rng.normal(size=(80, 6)).astype(np.float32)
    y = (0.9 * m1[:, 0] + 0.1 * rng.normal(size=80)).astype(np.float32)
    res = fit_eval_lomo_fusion({"m1": m1[:60], "m2": m2[:60]}, {"m1": m1[60:], "m2": m2[60:]}, y[:60], y[60:])
    assert res["lomo_delta_r2"]["m1"] > 0.3
    f2 = run_flagship_tme(cohort="tcga_brca")
    assert f2["clinical_use_permitted"] is False


def test_design_multi_objective_preserves_individual_metrics() -> None:
    wt = "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRK"
    out = evaluate_design_multi_objective(
        [{"name": "wt", "sequence": wt}, {"name": "random_ctrl", "sequence": "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYAC"}],
        wt_sequence=wt,
    )
    assert out["n_candidates"] == 2
    assert out["evaluators"][0]["control_type"] == "wt_reference"
    assert out["evaluators"][1]["control_type"] == "random_negative"


def test_five_state_hepatic_ogtt_and_critic() -> None:
    res = simulate_ogtt_five_state_hepatic(fasting_glucose_mg_dl=138.0, beta_cell_function=0.35, hepatic_egp_excess=1.5)
    assert res["model"] == "ogtt_five_state_hepatic_beta_ode_v0.3"
    assert res["clinical_use_permitted"] is False
    critic = ScientificCriticAgent()
    assert critic.critique(res).passed is True
    bad = {"clinical_use_permitted": True, "transitions": [{"transition_id": "x", "status": "INSUFFICIENT_EVIDENCE", "numeric_effect": 0.5}]}
    rep = critic.critique(bad)
    assert rep.passed is False and len(rep.findings) >= 2
    h = HypothesisRecord(hypothesis_id="h1", statement="KRAS G12D elevates MAPK/ERK")
    assert h.status == "proposed"
