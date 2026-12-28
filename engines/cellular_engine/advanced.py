"""Advanced Cellular Simulation extensions: BiGG JSON loader, E-Flux, synthetic lethality & Neural ODE."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from engines.cellular_engine.metabolism import MetabolicModel, Reaction, compare_knockout, solve_fba


def load_bigg_json_model(path: str | Path) -> MetabolicModel:
    """Parse an official BiGG Models JSON file into ASCLEPIA's MetabolicModel dataclass."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rxns: list[Reaction] = []
    obj_id = ""
    for r in raw["reactions"]:
        gpr = (r.get("gene_reaction_rule") or "").strip()
        # Prefix numeric-leading Entrez IDs (e.g. RECON1 '3939_AT1' -> 'G_3939_AT1') for valid Python AST parsing
        def _norm_tok(m: re.Match[str]) -> str:
            tok = m.group(1)
            if tok in {"and", "or"}:
                return tok
            if tok[0].isdigit():
                return f"G_{tok.upper()}"
            return tok.upper()

        gpr_norm = re.sub(r"\b([A-Za-z0-9_]+)\b", _norm_tok, gpr)
        if gpr_norm:
            try:
                ast.parse(gpr_norm, mode="eval")
            except SyntaxError:
                gpr_norm = ""
        rxns.append(
            Reaction(
                reaction_id=r["id"],
                name=r.get("name", r["id"]),
                stoichiometry={k: float(v) for k, v in r["metabolites"].items()},
                lower_bound=float(r["lower_bound"]),
                upper_bound=float(r["upper_bound"]),
                gpr=gpr_norm,
                pathway=r.get("subsystem") or "central_carbon",
            )
        )
        if float(r.get("objective_coefficient", 0.0)) > 0.0:
            obj_id = r["id"]
    return MetabolicModel(
        model_id=raw.get("id", "bigg_model"),
        name=raw.get("name", "BiGG Metabolic Model"),
        reactions=rxns,
        objective_reaction_id=obj_id or rxns[-1].reaction_id,
        description="Loaded from official BiGG Models JSON format.",
    )


def solve_eflux_fba(
    model: MetabolicModel,
    gene_expression: dict[str, float],
    *,
    max_bound_scale: float = 100.0,
) -> dict[str, Any]:
    """E-Flux expression-constrained FBA: scale reaction upper bounds by normalized gene expression."""
    if not gene_expression:
        return solve_fba(model)
    expr_upper = {k.upper(): max(0.0, float(v)) for k, v in gene_expression.items()}
    max_expr = max(expr_upper.values()) if expr_upper else 1.0
    max_expr = max(max_expr, 1e-8)

    overrides: dict[str, tuple[float | None, float | None]] = {}
    for r in model.reactions:
        if not r.gpr.strip():
            continue
        genes_in_r = [tok.upper() for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", r.gpr) if tok not in {"and", "or"}]
        matched = [expr_upper[g] for g in genes_in_r if g in expr_upper]
        if matched:
            rel = min(1.0, (sum(matched) / len(matched)) / max_expr)
            ub = min(r.upper_bound, max(0.0, rel * max_bound_scale))
            lb = max(r.lower_bound, -ub) if r.lower_bound < 0 else r.lower_bound
            overrides[r.reaction_id] = (lb, ub)
    res = solve_fba(model, bound_overrides=overrides)
    res["constrained_reactions"] = sorted(overrides.keys())
    return res


def synthetic_lethality_screen(model: MetabolicModel, candidate_genes: list[str] | None = None) -> dict[str, Any]:
    """Identify synthetic-lethal gene pairs (viable alone, lethal when co-deleted)."""
    genes = [g.upper() for g in (candidate_genes or model.genes[:12])]
    wt = solve_fba(model)["objective_value"]
    single_fit = {g: compare_knockout(model, [g])["relative_fitness"] for g in genes}
    sl_pairs: list[dict[str, Any]] = []
    for i in range(len(genes)):
        for j in range(i + 1, len(genes)):
            ga, gb = genes[i], genes[j]
            if single_fit[ga] < 0.05 or single_fit[gb] < 0.05:
                continue
            dko = compare_knockout(model, [ga, gb])
            if dko["relative_fitness"] < 0.05:
                sl_pairs.append(
                    {
                        "gene_a": ga,
                        "gene_b": gb,
                        "single_a_fitness": single_fit[ga],
                        "single_b_fitness": single_fit[gb],
                        "double_ko_fitness": dko["relative_fitness"],
                    }
                )
    return {
        "model_id": model.model_id,
        "wt_objective": wt,
        "genes_screened": genes,
        "n_pairs_tested": len(genes) * (len(genes) - 1) // 2,
        "synthetic_lethal_pairs": sl_pairs,
    }


class PathwayNeuralODE(nn.Module):
    """Lightweight continuous-depth Neural ODE (RK4 integrator) for dynamic cell-state modeling."""

    def __init__(self, state_dim: int = 5, hidden_dim: int = 24) -> None:
        super().__init__()
        self.vf = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, state_dim),
        )

    def rk4_step(self, y: torch.Tensor, dt: float) -> torch.Tensor:
        k1 = self.vf(y)
        k2 = self.vf(y + 0.5 * dt * k1)
        k3 = self.vf(y + 0.5 * dt * k2)
        k4 = self.vf(y + dt * k3)
        return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def rollout(self, y0: torch.Tensor, n_steps: int = 20, dt: float = 0.25) -> torch.Tensor:
        states = [y0]
        y = y0
        for _ in range(n_steps):
            y = self.rk4_step(y, dt)
            states.append(y)
        return torch.stack(states, dim=1)  # (batch, n_steps+1, state_dim)


def apply_human_media_constraints(
    model: MetabolicModel,
    *,
    glucose_uptake: float = 1.0,
    glutamine_uptake: float = 0.0,
    o2_uptake: float = 10.0,
) -> MetabolicModel:
    """Constrain a human BiGG model (e.g. RECON1) to finite physiological medium bounds.

    Closes all organic carbon/energy uptake exchanges (setting lb >= 0), leaves essential
    inorganic ions/gases open, and limits glucose, glutamine, and O2 uptake to realistic rates.
    """
    m = model.copy()
    inorganic_open = {
        "EX_h2o_e", "EX_h_e", "EX_pi_e", "EX_nh4_e", "EX_na1_e", "EX_k_e",
        "EX_cl_e", "EX_so4_e", "EX_hco3_e", "EX_co2_e", "EX_ca2_e", "EX_fe2_e",
    }
    media_caps = {
        "EX_glc__D_e": -abs(glucose_uptake),
        "EX_gln__L_e": -abs(glutamine_uptake),
        "EX_o2_e": -abs(o2_uptake),
    }
    for r in m.reactions:
        if r.reaction_id.startswith("EX_"):
            if r.reaction_id in media_caps:
                r.lower_bound = media_caps[r.reaction_id]
                r.upper_bound = max(r.upper_bound, 0.0)
            elif r.reaction_id in inorganic_open:
                r.lower_bound = max(r.lower_bound, -1000.0)
                r.upper_bound = min(r.upper_bound, 1000.0)
            else:
                # Prevent unmodeled free carbon/ATP uptake; allow secretion (>= 0)
                r.lower_bound = max(r.lower_bound, 0.0)
                r.upper_bound = min(r.upper_bound, 1000.0)
        elif r.reaction_id.startswith(("SK_", "DM_")) and r.reaction_id != "DM_atp_c_":
            # Close sink/demand reverse uptake leaks in BiGG RECON1
            r.lower_bound = max(r.lower_bound, 0.0)
            r.upper_bound = min(r.upper_bound, 1000.0)
        else:
            r.lower_bound = max(r.lower_bound, -1000.0)
            r.upper_bound = min(r.upper_bound, 1000.0)
    return m


def ensure_human_atp_demand(model: MetabolicModel) -> tuple[MetabolicModel, str]:
    """Attach a physiological ATP hydrolysis demand reaction (ATP + H2O -> ADP + Pi + H+)."""
    m = model.copy()
    existing = next((r.reaction_id for r in m.reactions if r.reaction_id in {"ATPM", "DM_atp_c_"}), None)
    if existing:
        m.objective_reaction_id = existing
        return m, existing
    atp_rxn = Reaction(
        reaction_id="ASCL_ATPM_DEMAND",
        name="Cytosolic ATP hydrolysis maintenance demand",
        stoichiometry={"atp_c": -1.0, "h2o_c": -1.0, "adp_c": 1.0, "pi_c": 1.0, "h_c": 1.0},
        lower_bound=0.0,
        upper_bound=1000.0,
        gpr="",
        pathway="maintenance",
    )
    m.reactions.append(atp_rxn)
    if "atp_c" not in m.metabolites:
        m.metabolites.append("atp_c")
    m.objective_reaction_id = atp_rxn.reaction_id
    return m, atp_rxn.reaction_id


def detect_zero_carbon_atp_loop(model: MetabolicModel, atp_demand_id: str) -> dict[str, Any]:
    """Detect thermodynamically inconsistent free-ATP futile loops under zero carbon/O2 uptake."""
    zero_m = apply_human_media_constraints(model, glucose_uptake=0.0, glutamine_uptake=0.0, o2_uptake=0.0)
    sol = solve_fba(zero_m, objective_reaction_id=atp_demand_id)
    loop_rxns = sorted(
        [(k, v) for k, v in sol["fluxes"].items() if abs(v) > 10.0 and k != atp_demand_id],
        key=lambda kv: -abs(kv[1]),
    )[:10]
    return {
        "zero_carbon_atp_flux": sol["objective_value"],
        "has_thermodynamic_atp_loop": sol["objective_value"] > 1e-3,
        "top_loop_reactions": [{"reaction_id": k, "flux": v} for k, v in loop_rxns],
    }
