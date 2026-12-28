"""Dynamic ODE pathway simulation, sensitivity analysis, and single-cell GRN inference."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge


def simulate_signaling_ode(
    *,
    t_end: float = 20.0,
    n_points: int = 81,
    k_ras_act: float = 1.0,
    k_raf_act: float = 1.2,
    k_mek_act: float = 1.1,
    k_erk_act: float = 1.0,
    k_decay: float = 0.6,
    p53_inhibition: float = 0.3,
    ras_constitutive_boost: float = 0.0,
    initial_state: list[float] | None = None,
) -> dict[str, Any]:
    """Simulate a simplified MAPK/ERK + p53 feedback signaling cascade via Hill-kinetic ODEs.

    State vector: [RAS_active, RAF_active, MEK_active, ERK_active, p53_active].
    """
    y0 = np.array(initial_state if initial_state is not None else [0.2, 0.1, 0.1, 0.05, 0.2], dtype=np.float64)

    def rhs(_t: float, y: np.ndarray) -> list[float]:
        ras, raf, mek, erk, p53 = np.clip(y, 0.0, 5.0)
        # Receptor drive + optional oncogenic constitutive activation (e.g., KRAS G12D)
        d_ras = (k_ras_act * 0.6 + ras_constitutive_boost) * (1.0 - ras) - k_decay * ras
        d_raf = k_raf_act * (ras / (0.3 + ras)) * (1.0 - raf) - k_decay * raf
        d_mek = k_mek_act * (raf / (0.3 + raf)) * (1.0 - mek) - k_decay * mek
        d_erk = k_erk_act * (mek / (0.3 + mek)) * (1.0 - erk) / (1.0 + p53_inhibition * p53) - k_decay * erk
        # Delayed p53 negative feedback response
        d_p53 = 0.5 * erk * (1.0 - p53) - 0.35 * p53
        return [d_ras, d_raf, d_mek, d_erk, d_p53]

    t_eval = np.linspace(0.0, t_end, n_points)
    sol = solve_ivp(rhs, (0.0, t_end), y0, method="RK45", t_eval=t_eval)
    species = ["RAS_active", "RAF_active", "MEK_active", "ERK_active", "p53_active"]
    steady = {species[i]: round(float(sol.y[i, -1]), 5) for i in range(len(species))}
    return {
        "species": species,
        "time": [round(float(t), 4) for t in sol.t],
        "trajectories": {species[i]: [round(float(v), 5) for v in sol.y[i]] for i in range(len(species))},
        "steady_state": steady,
        "success": bool(sol.success),
    }


def ode_parameter_sensitivity(base_kwargs: dict[str, Any] | None = None, eps: float = 0.05) -> dict[str, float]:
    """Compute normalized local sensitivity of steady-state ERK_active to key kinetic parameters."""
    params = dict(base_kwargs or {})
    base = simulate_signaling_ode(**params)["steady_state"]["ERK_active"]
    sensitivities: dict[str, float] = {}
    for key in ("k_ras_act", "k_raf_act", "k_mek_act", "k_erk_act", "k_decay", "p53_inhibition"):
        p_val = float(params.get(key, {"k_ras_act": 1.0, "k_raf_act": 1.2, "k_mek_act": 1.1, "k_erk_act": 1.0, "k_decay": 0.6, "p53_inhibition": 0.3}[key]))
        p_hi = {**params, key: p_val * (1.0 + eps)}
        val_hi = simulate_signaling_ode(**p_hi)["steady_state"]["ERK_active"]
        denom = max(abs(base) * eps, 1e-8)
        sensitivities[key] = round((val_hi - base) / denom, 4)
    return sensitivities


def analyze_expression_and_grn(
    expression_matrix: np.ndarray,
    gene_names: list[str],
    *,
    n_pcs: int = 4,
    alpha: float = 1.0,
    top_edges: int = 12,
) -> dict[str, Any]:
    """Normalize single-cell/bulk expression counts (log1p CPM-like), run PCA, and infer Ridge GRN."""
    X = np.asarray(expression_matrix, dtype=np.float64)
    lib_sizes = np.maximum(X.sum(axis=1, keepdims=True), 1.0)
    X_norm = np.log1p(X / lib_sizes * 1e4)
    X_z = (X_norm - X_norm.mean(axis=0)) / (X_norm.std(axis=0) + 1e-8)

    n_comp = max(1, min(n_pcs, X_z.shape[0] - 1, X_z.shape[1]))
    pca = PCA(n_components=n_comp)
    pcs = pca.fit_transform(X_z)

    # Infer directed regulatory weights via per-gene Ridge regression
    n_genes = X_z.shape[1]
    edges: list[dict[str, Any]] = []
    for target in range(n_genes):
        idx = [j for j in range(n_genes) if j != target]
        reg = Ridge(alpha=alpha)
        reg.fit(X_z[:, idx], X_z[:, target])
        for pos, src in enumerate(idx):
            w = float(reg.coef_[pos])
            edges.append({"source": gene_names[src], "target": gene_names[target], "weight": round(w, 4)})
    edges.sort(key=lambda e: abs(e["weight"]), reverse=True)
    return {
        "n_cells": int(X.shape[0]),
        "n_genes": int(n_genes),
        "pca_explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "pca_coords": np.round(pcs, 4).tolist(),
        "top_grn_edges": edges[:top_edges],
        "scgpt_adapter_available": False,
        "normalization": "log1p_library_size_1e4_zscore",
    }
