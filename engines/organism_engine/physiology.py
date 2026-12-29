"""Phase 13: Organism-level physiological extension (experimental, reference ODE only).

Implements a classic two-compartment Bergman minimal glucose-insulin ODE coupled with
a phenomenological inflammatory cytokine term (IL-6-like insulin resistance modulation).
Explicitly flagged ``extension_experimental=True, experimentally_validated=False`` —
NOT a clinical or patient-specific predictor.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.integrate import solve_ivp


def simulate_glucose_insulin_inflammation(
    *,
    t_end_min: float = 180.0,
    n_points: int = 60,
    glucose_bolus_mg_dl: float = 140.0,
    cytokine_level: float = 0.0,
    p1_gb_effectiveness: float = 0.028,
    p2_ins_decay: float = 0.025,
    p3_ins_sensitivity: float = 1.3e-5,
    insulin_clearance_min: float = 0.25,
) -> dict[str, Any]:
    """Simulate plasma glucose G (mg/dL), remote insulin action X (1/min), and insulin I (mU/L)."""
    G_b = 90.0
    I_b = 10.0
    # Inflammatory cytokine reduces insulin sensitivity (phenomenological coupling in [0, 1])
    cyt = float(np.clip(cytokine_level, 0.0, 1.0))
    eff_p3 = p3_ins_sensitivity * (1.0 - 0.55 * cyt)

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        G, X, I_ = y
        dG = -(p1_gb_effectiveness + X) * G + p1_gb_effectiveness * G_b
        dX = -p2_ins_decay * X + eff_p3 * max(0.0, I_ - I_b)
        dI = -insulin_clearance_min * (I_ - I_b) + 0.05 * max(0.0, G - G_b)
        return np.array([dG, dX, dI], dtype=np.float64)

    t_eval = np.linspace(0.0, t_end_min, n_points)
    y0 = np.array([G_b + glucose_bolus_mg_dl, 0.0, I_b + 35.0], dtype=np.float64)
    sol = solve_ivp(rhs, (0.0, t_end_min), y0, t_eval=t_eval, method="RK45", rtol=1e-6, atol=1e-8)

    G_tr, X_tr, I_tr = sol.y
    auc_excess = float(np.trapezoid(np.maximum(0.0, G_tr - G_b), t_eval))
    return {
        "model": "bergman_minimal_glucose_insulin_cytokine_v0.1",
        "extension_experimental": True,
        "in_silico_only": True,
        "experimentally_validated": False,
        "clinical_use_permitted": False,
        "parameters": {
            "glucose_bolus_mg_dl": glucose_bolus_mg_dl,
            "cytokine_level": cyt,
            "effective_insulin_sensitivity_p3": eff_p3,
        },
        "time_min": [round(float(t), 2) for t in t_eval],
        "glucose_mg_dl": [round(float(v), 3) for v in G_tr],
        "insulin_mu_l": [round(float(v), 3) for v in I_tr],
        "remote_insulin_action_x": [round(float(v), 6) for v in X_tr],
        "summary": {
            "peak_glucose_mg_dl": round(float(G_tr.max()), 2),
            "final_glucose_mg_dl": round(float(G_tr[-1]), 2),
            "excess_glucose_auc_mg_min_dl": round(auc_excess, 1),
        },
        "warnings": [
            "Reference physiological ODE extension only; not calibrated to clinical patient cohorts."
        ],
    }


def simulate_ogtt_four_state(
    *,
    t_end_min: float = 180.0,
    n_points: int = 181,
    oral_glucose_dose_mg_dl: float = 120.0,
    k_abs_min: float = 0.035,
    p1_gb_effectiveness: float = 0.025,
    p2_ins_decay: float = 0.025,
    p3_ins_sensitivity: float = 1.6e-5,
    insulin_gain: float = 0.22,
    insulin_clearance_min: float = 0.12,
    cytokine_level: float = 0.0,
) -> dict[str, Any]:
    """4-state oral glucose tolerance ODE adding an explicit gut-absorption compartment Q_gut.

    States: Q_gut (unabsorbed oral glucose eq., mg/dL), G (plasma glucose, mg/dL),
    X (remote insulin action, 1/min), I (plasma insulin, mU/L).
    Experimental research model only — clinical_use_permitted=False.
    """
    G_b, I_b = 90.0, 10.0
    cyt = float(np.clip(cytokine_level, 0.0, 1.0))
    eff_p3 = p3_ins_sensitivity * (1.0 - 0.55 * cyt)

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        Q_gut, G, X, I_ = y
        ra = k_abs_min * max(0.0, Q_gut)
        dQ = -ra
        dG = ra - (p1_gb_effectiveness + X) * G + p1_gb_effectiveness * G_b
        dX = -p2_ins_decay * X + eff_p3 * max(0.0, I_ - I_b)
        dI = -insulin_clearance_min * (I_ - I_b) + insulin_gain * max(0.0, G - G_b)
        return np.array([dQ, dG, dX, dI], dtype=np.float64)

    t_eval = np.linspace(0.0, t_end_min, n_points)
    y0 = np.array([oral_glucose_dose_mg_dl, G_b, 0.0, I_b], dtype=np.float64)
    sol = solve_ivp(rhs, (0.0, t_end_min), y0, t_eval=t_eval, method="RK45", rtol=1e-6, atol=1e-8)
    Q_tr, G_tr, X_tr, I_tr = sol.y
    return {
        "model": "ogtt_four_state_gut_absorption_ode_v0.2",
        "extension_experimental": True,
        "in_silico_only": True,
        "experimentally_validated": False,
        "clinical_use_permitted": False,
        "time_min": [round(float(t), 2) for t in t_eval],
        "gut_glucose_eq_mg_dl": [round(float(v), 3) for v in Q_tr],
        "glucose_mg_dl": [round(float(v), 3) for v in G_tr],
        "insulin_mu_l": [round(float(v), 3) for v in I_tr],
        "remote_insulin_action_x": [round(float(v), 6) for v in X_tr],
        "summary": {
            "peak_glucose_mg_dl": round(float(G_tr.max()), 2),
            "peak_time_min": round(float(t_eval[int(np.argmax(G_tr))]), 1),
            "final_glucose_mg_dl": round(float(G_tr[-1]), 2),
            "excess_glucose_auc_mg_min_dl": round(float(np.trapezoid(np.maximum(0.0, G_tr - G_b), t_eval)), 1),
        },
        "warnings": [
            "Experimental 4-state oral-absorption ODE; not validated on individual clinical patients."
        ],
    }


def simulate_ogtt_five_state_hepatic(
    *,
    t_end_min: float = 180.0,
    n_points: int = 181,
    oral_glucose_dose_mg_dl: float = 120.0,
    k_abs_min: float = 0.035,
    p1_gb_effectiveness: float = 0.025,
    p2_ins_decay: float = 0.025,
    p3_ins_sensitivity: float = 1.6e-5,
    insulin_gain: float = 0.22,
    insulin_clearance_min: float = 0.12,
    fasting_glucose_mg_dl: float = 90.0,
    beta_cell_function: float = 1.0,
    hepatic_egp_excess: float = 0.0,
) -> dict[str, Any]:
    """5-state OGTT ODE adding fasting hepatic glucose production (EGP) & beta-cell function.

    States: Q_gut, G (plasma glucose), X (remote insulin action), I (insulin), H (hepatic EGP excess).
    Explicitly separates insulin resistance, beta-cell secretion capacity, and fasting EGP.
    Experimental research model only — clinical_use_permitted=False.
    """
    G_b = float(fasting_glucose_mg_dl)
    I_b = 10.0
    bcf = float(np.clip(beta_cell_function, 0.05, 1.5))

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        Q_gut, G, X, I_, H = y
        ra = k_abs_min * max(0.0, Q_gut)
        dQ = -ra
        dH = -0.02 * (H - hepatic_egp_excess)
        dG = ra + max(0.0, H) - (p1_gb_effectiveness + X) * G + p1_gb_effectiveness * G_b
        dX = -p2_ins_decay * X + p3_ins_sensitivity * max(0.0, I_ - I_b)
        dI = -insulin_clearance_min * (I_ - I_b) + (insulin_gain * bcf) * max(0.0, G - G_b)
        return np.array([dQ, dG, dX, dI, dH], dtype=np.float64)

    t_eval = np.linspace(0.0, t_end_min, n_points)
    y0 = np.array([oral_glucose_dose_mg_dl, G_b, 0.0, I_b, hepatic_egp_excess], dtype=np.float64)
    sol = solve_ivp(rhs, (0.0, t_end_min), y0, t_eval=t_eval, method="RK45", rtol=1e-6, atol=1e-8)
    Q_tr, G_tr, X_tr, I_tr, H_tr = sol.y
    return {
        "model": "ogtt_five_state_hepatic_beta_ode_v0.3",
        "extension_experimental": True,
        "in_silico_only": True,
        "experimentally_validated": False,
        "clinical_use_permitted": False,
        "time_min": [round(float(t), 2) for t in t_eval],
        "glucose_mg_dl": [round(float(v), 3) for v in G_tr],
        "insulin_mu_l": [round(float(v), 3) for v in I_tr],
        "hepatic_egp_excess": [round(float(v), 3) for v in H_tr],
        "summary": {
            "fasting_glucose_mg_dl": round(G_b, 2),
            "peak_glucose_mg_dl": round(float(G_tr.max()), 2),
            "two_hour_glucose_mg_dl": round(float(np.interp(120.0, t_eval, G_tr)), 2),
            "final_glucose_mg_dl": round(float(G_tr[-1]), 2),
            "excess_glucose_auc_mg_min_dl": round(float(np.trapezoid(np.maximum(0.0, G_tr - G_b), t_eval)), 1),
        },
        "warnings": [
            "Experimental 5-state physiological ODE with fasting EGP & beta-cell terms; not approved for clinical use."
        ],
    }
