"""Unit & scientific validation tests for Phase 3 Cellular Simulation Engine."""

from __future__ import annotations

import numpy as np

from core.schemas.contracts import EngineInput
from engines.cellular_engine import CellularSimulationEngine
from engines.cellular_engine.metabolism import build_human_core_model, compare_knockout, evaluate_gpr, solve_fba
from models.cellular.perturbation_model import PerturbationResponseModel


def test_gpr_boolean_logic():
    assert evaluate_gpr("(HK1 or HK2)", {"HK1"}) is True
    assert evaluate_gpr("(HK1 or HK2)", {"HK1", "HK2"}) is False
    assert evaluate_gpr("(PDHA1 and PDHB)", {"PDHA1"}) is False
    assert evaluate_gpr("", {"ANY"}) is True


def test_fba_mass_balance_and_knockouts():
    model = build_human_core_model()
    wt = solve_fba(model)
    assert wt["status"] == "optimal"
    assert wt["objective_value"] > 0.0
    assert wt["mass_balance_max_residual"] < 1e-8

    # Knocking out redundant HK1 alone should preserve growth
    hk1 = compare_knockout(model, ["HK1"])
    assert hk1["relative_fitness"] == 1.0

    # Double KO of HK1 + HK2 blocks glycolysis entry -> essential / infeasible
    hk_dko = compare_knockout(model, ["HK1", "HK2"])
    assert hk_dko["essential_under_model"] is True
    assert "HK" in hk_dko["disabled_reactions"]


def test_fva_and_ode_ras_constitutive_boost():
    eng = CellularSimulationEngine()
    fva_out = eng.run(EngineInput(task="fva", payload={"fraction_of_optimum": 0.9}))
    assert fva_out.results["fva_bounds"]["BIOMASS"]["max"] >= fva_out.results["fva_bounds"]["BIOMASS"]["min"]

    wt_ode = eng.run(EngineInput(task="ode_simulate", payload={"ras_constitutive_boost": 0.0}))
    mut_ode = eng.run(EngineInput(task="ode_simulate", payload={"ras_constitutive_boost": 0.8}))
    assert mut_ode.results["steady_state"]["ERK_active"] > wt_ode.results["steady_state"]["ERK_active"]
    assert mut_ode.results["erk_parameter_sensitivity"]["k_decay"] < 0.0


def test_grn_and_perturbation_model():
    eng = CellularSimulationEngine()
    grn = eng.run(EngineInput(task="grn_analysis", payload={}, seed=7))
    assert len(grn.results["top_grn_edges"]) == 12
    assert sum(grn.results["pca_explained_variance_ratio"]) <= 1.0001

    rng = np.random.default_rng(42)
    X = rng.normal(size=(60, 5))
    W = np.array([[1.2, -0.5], [0.0, 0.8], [-0.7, 0.3], [0.4, 0.4], [0.2, -0.9]])
    Y = X @ W + rng.normal(scale=0.1, size=(60, 2))
    pm = PerturbationResponseModel()
    rep = pm.fit_evaluate(X, Y)
    assert rep["r2_score"] > 0.85
    assert rep["r2_score"] > rep["baseline_mean_r2"]
