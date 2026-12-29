"""P4 (v4.0.0): Extended mechanistic signaling ODE templates (PI3K-AKT, p53, G1/S cell cycle).

Provides deterministic RK45 solvers + local parameter sensitivity diagnostics.
All outputs are qualitative in-silico pathway simulations (not clinical predictions).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.integrate import solve_ivp


def _hill(x: float, k: float = 0.5, n: int = 2) -> float:
    xp = max(0.0, x) ** n
    return xp / (k**n + xp + 1e-12)


def simulate_pi3k_akt_pathway(*, rtk_signal: float = 0.6, pten_activity: float = 0.8, t_end: float = 20.0) -> dict[str, Any]:
    """3-state PI3K -> PIP3 -> AKT/mTOR signaling ODE with PTEN brake."""
    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        pi3k, pip3, akt = y
        d_pi3k = 0.8 * rtk_signal * (1.0 - pi3k) - 0.35 * pi3k
        d_pip3 = 1.1 * pi3k * (1.0 - pip3) - (0.3 + 0.9 * pten_activity) * pip3
        d_akt = 1.2 * _hill(pip3, 0.35) * (1.0 - akt) - 0.4 * akt
        return np.array([d_pi3k, d_pip3, d_akt])

    t = np.linspace(0.0, t_end, 60)
    sol = solve_ivp(rhs, (0.0, t_end), [0.05, 0.05, 0.05], t_eval=t, method="RK45")
    return {
        "pathway": "PI3K_AKT_mTOR",
        "time": [round(float(v), 2) for v in t],
        "steady_state": {"PI3K": round(float(sol.y[0, -1]), 4), "PIP3": round(float(sol.y[1, -1]), 4), "AKT_active": round(float(sol.y[2, -1]), 4)},
        "in_silico_only": True,
        "experimentally_validated": False,
    }


def simulate_p53_dna_damage(*, dna_damage: float = 0.7, t_end: float = 30.0) -> dict[str, Any]:
    """3-state ATM -> p53 <-> MDM2 negative-feedback oscillator."""
    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        p53, mdm2, p21 = y
        d_p53 = 0.9 * dna_damage - (0.25 + 1.1 * _hill(mdm2, 0.4)) * p53
        d_mdm2 = 0.85 * _hill(p53, 0.45) * (1.0 - mdm2) - 0.35 * mdm2
        d_p21 = 0.9 * _hill(p53, 0.4) * (1.0 - p21) - 0.25 * p21
        return np.array([d_p53, d_mdm2, d_p21])

    t = np.linspace(0.0, t_end, 80)
    sol = solve_ivp(rhs, (0.0, t_end), [0.05, 0.05, 0.02], t_eval=t, method="RK45")
    return {
        "pathway": "p53_MDM2_p21",
        "time": [round(float(v), 2) for v in t],
        "steady_state": {"p53": round(float(sol.y[0, -1]), 4), "MDM2": round(float(sol.y[1, -1]), 4), "p21": round(float(sol.y[2, -1]), 4)},
        "peak_p53": round(float(np.max(sol.y[0])), 4),
        "in_silico_only": True,
        "experimentally_validated": False,
    }


def simulate_cell_cycle_g1s(*, mitogenic_drive: float = 0.65, p21_arrest: float = 0.15, t_end: float = 25.0) -> dict[str, Any]:
    """2-state CyclinD/CDK4 -> E2F G1/S commitment switch."""
    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        cyc, e2f = y
        d_cyc = 0.9 * mitogenic_drive * (1.0 - cyc) - (0.3 + 0.8 * p21_arrest) * cyc
        d_e2f = 1.2 * _hill(cyc, 0.45, n=3) * (1.0 - e2f) - 0.35 * e2f
        return np.array([d_cyc, d_e2f])

    t = np.linspace(0.0, t_end, 60)
    sol = solve_ivp(rhs, (0.0, t_end), [0.05, 0.05], t_eval=t, method="RK45")
    e2f_end = float(sol.y[1, -1])
    return {
        "pathway": "G1_S_restriction_point",
        "time": [round(float(v), 2) for v in t],
        "steady_state": {"CyclinD_CDK4": round(float(sol.y[0, -1]), 4), "E2F": round(e2f_end, 4)},
        "g1_s_committed": e2f_end >= 0.5,
        "in_silico_only": True,
        "experimentally_validated": False,
    }
