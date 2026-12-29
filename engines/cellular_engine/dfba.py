"""v4.4.0: Dynamic Flux Balance Analysis (dFBA) simulator coupling ODE uptake to steady-state LP."""

from __future__ import annotations

from typing import Any

from engines.cellular_engine.metabolism import MetabolicModel, build_human_core_model, solve_fba


def simulate_dfba(
    model: MetabolicModel | None = None,
    *,
    t_end_hr: float = 12.0,
    dt_hr: float = 0.5,
    initial_biomass_g_l: float = 0.1,
    initial_glucose_mM: float = 10.0,
    v_max_glc: float = 10.0,
    k_m_glc: float = 0.5,
    oxygen_ub: float = 30.0,
) -> dict[str, Any]:
    """Euler-stepped dFBA coupling Michaelis-Menten glucose uptake to instantaneous FBA."""
    m = (model or build_human_core_model()).copy()
    n_steps = max(1, int(round(t_end_hr / dt_hr)))
    X = float(initial_biomass_g_l)
    G = float(initial_glucose_mM)
    t_pts, x_pts, g_pts, mu_pts, lac_pts = [0.0], [X], [G], [0.0], [0.0]

    for s in range(1, n_steps + 1):
        # Michaelis-Menten glucose uptake upper bound capped by available extracellular pool
        q_max = v_max_glc * (G / (k_m_glc + G + 1e-12))
        q_pool_cap = G / max(X * dt_hr, 1e-9)
        glc_ub = max(0.0, min(q_max, q_pool_cap))
        sol = solve_fba(m, bound_overrides={"EX_GLC": (0.0, glc_ub), "EX_O2": (0.0, oxygen_ub)})
        if sol["status"] != "optimal":
            mu = 0.0
            v_glc = 0.0
            v_lac = 0.0
        else:
            mu = float(sol["objective_value"])
            v_glc = float(sol["fluxes"].get("EX_GLC", 0.0))
            v_lac = float(sol["fluxes"].get("EX_LAC", 0.0))
        X = max(1e-6, X + mu * X * dt_hr)
        G = max(0.0, G - v_glc * X * dt_hr)
        t_pts.append(round(s * dt_hr, 3))
        x_pts.append(round(X, 5))
        g_pts.append(round(G, 5))
        mu_pts.append(round(mu, 5))
        lac_pts.append(round(v_lac, 5))

    return {
        "model_id": f"dfba_{m.model_id}",
        "time_hr": t_pts,
        "biomass_g_l": x_pts,
        "glucose_mM": g_pts,
        "growth_rate_hr_inv": mu_pts,
        "lactate_flux": lac_pts,
        "summary": {
            "final_biomass_g_l": x_pts[-1],
            "final_glucose_mM": g_pts[-1],
            "peak_growth_rate_hr_inv": max(mu_pts),
            "glucose_depleted": g_pts[-1] < 0.1,
        },
        "in_silico_only": True,
        "experimentally_validated": False,
    }
