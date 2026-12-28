"""Exact LP-based Flux Balance Analysis (FBA), FVA, and GPR gene-knockout simulator."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linprog


@dataclass
class Reaction:
    reaction_id: str
    name: str
    stoichiometry: dict[str, float]  # negative = consumed, positive = produced
    lower_bound: float = 0.0
    upper_bound: float = 1000.0
    gpr: str = ""  # boolean expression of genes, e.g. "(HK1 or HK2)" or "(PDHA1 and PDHB)"
    pathway: str = "central_carbon"


@dataclass
class MetabolicModel:
    model_id: str
    name: str
    reactions: list[Reaction]
    objective_reaction_id: str
    description: str = ""
    metabolites: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.metabolites:
            mets: set[str] = set()
            for r in self.reactions:
                mets.update(r.stoichiometry.keys())
            self.metabolites = sorted(mets)

    @property
    def genes(self) -> list[str]:
        found: set[str] = set()
        for r in self.reactions:
            if not r.gpr.strip():
                continue
            tree = ast.parse(r.gpr, mode="eval")
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    found.add(node.id.upper())
        return sorted(found)

    def stoichiometric_matrix(self) -> np.ndarray:
        met_idx = {m: i for i, m in enumerate(self.metabolites)}
        S = np.zeros((len(self.metabolites), len(self.reactions)), dtype=np.float64)
        for j, r in enumerate(self.reactions):
            for met, coef in r.stoichiometry.items():
                S[met_idx[met], j] = float(coef)
        return S

    def copy(self) -> "MetabolicModel":
        return MetabolicModel(
            model_id=self.model_id,
            name=self.name,
            reactions=[
                Reaction(
                    reaction_id=r.reaction_id,
                    name=r.name,
                    stoichiometry=dict(r.stoichiometry),
                    lower_bound=r.lower_bound,
                    upper_bound=r.upper_bound,
                    gpr=r.gpr,
                    pathway=r.pathway,
                )
                for r in self.reactions
            ],
            objective_reaction_id=self.objective_reaction_id,
            description=self.description,
        )


def evaluate_gpr(gpr: str, knockout_genes: set[str]) -> bool:
    """Return True if the reaction remains active given a set of knocked-out genes."""
    expr = gpr.strip()
    if not expr:
        return True
    ko = {g.upper() for g in knockout_genes}
    tree = ast.parse(expr, mode="eval")

    def _eval(node: ast.AST) -> bool:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Name):
            return node.id.upper() not in ko
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(_eval(v) for v in node.values)
            if isinstance(node.op, ast.Or):
                return any(_eval(v) for v in node.values)
        raise ValueError(f"Unsupported GPR syntax: {expr}")

    return _eval(tree)


def build_human_core_model() -> MetabolicModel:
    """Construct a compact, mass-balanced core human central carbon metabolism model.

    Captures glycolysis, lactate fermentation (Warburg effect), pyruvate dehydrogenase,
    TCA cycle, oxidative phosphorylation, glutaminolysis, ATP maintenance, and biomass.
    Carbon & redox stoichiometry are kept explicitly balanced across key junctions.
    """
    rxns = [
        # Exchange reactions
        Reaction("EX_GLC", "Glucose uptake", {"glc_c": 1.0}, lower_bound=0.0, upper_bound=10.0, pathway="exchange"),
        Reaction("EX_GLN", "Glutamine uptake", {"gln_c": 1.0}, lower_bound=0.0, upper_bound=5.0, pathway="exchange"),
        Reaction("EX_O2", "Oxygen uptake", {"o2_c": 1.0}, lower_bound=0.0, upper_bound=30.0, pathway="exchange"),
        Reaction("EX_LAC", "Lactate secretion", {"lac_c": -1.0}, lower_bound=0.0, upper_bound=20.0, pathway="exchange"),
        Reaction("EX_CO2", "CO2 secretion", {"co2_c": -1.0}, lower_bound=0.0, upper_bound=100.0, pathway="exchange"),
        # Glycolysis (lumped redox-aware intermediates)
        Reaction("HK", "Hexokinase", {"glc_c": -1.0, "atp_c": -1.0, "g6p_c": 1.0, "adp_c": 1.0}, 0.0, 100.0, "(HK1 or HK2)", "glycolysis"),
        Reaction("PFK", "Phosphofructokinase", {"g6p_c": -1.0, "atp_c": -1.0, "fbp_c": 1.0, "adp_c": 1.0}, 0.0, 100.0, "(PFKM or PFKP)", "glycolysis"),
        Reaction("GAPDH_PGK", "Lower glycolysis to pyruvate", {"fbp_c": -1.0, "adp_c": -4.0, "nad_c": -2.0, "pyr_c": 2.0, "atp_c": 4.0, "nadh_c": 2.0}, 0.0, 100.0, "(GAPDH and PKM)", "glycolysis"),
        # Pentose phosphate pathway (supplies ribose/precursor proxy, redox balanced)
        Reaction("G6PD", "Pentose phosphate shunt", {"g6p_c": -1.0, "nad_c": -1.0, "r5p_c": 1.0, "co2_c": 1.0, "nadh_c": 1.0}, 0.0, 50.0, "G6PD", "ppp"),
        # Lactate fermentation
        Reaction("LDH", "Lactate dehydrogenase", {"pyr_c": -1.0, "nadh_c": -1.0, "lac_c": 1.0, "nad_c": 1.0}, 0.0, 100.0, "(LDHA or LDHB)", "fermentation"),
        # TCA entry & cycle
        Reaction("PDH", "Pyruvate dehydrogenase", {"pyr_c": -1.0, "nad_c": -1.0, "accoa_c": 1.0, "co2_c": 1.0, "nadh_c": 1.0}, 0.0, 100.0, "(PDHA1 and PDHB)", "tca"),
        Reaction("CS_IDH", "Citrate synthase to aKG", {"accoa_c": -1.0, "oaa_c": -1.0, "nad_c": -1.0, "akg_c": 1.0, "co2_c": 1.0, "nadh_c": 1.0}, 0.0, 100.0, "(CS and IDH1)", "tca"),
        Reaction("AKGDH_MDH", "aKG to oxaloacetate", {"akg_c": -1.0, "adp_c": -1.0, "nad_c": -3.0, "oaa_c": 1.0, "co2_c": 1.0, "atp_c": 1.0, "nadh_c": 3.0}, 0.0, 100.0, "(OGDH and MDH2)", "tca"),
        # Glutaminolysis anaplerosis
        Reaction("GLS", "Glutaminase", {"gln_c": -1.0, "akg_c": 1.0, "nadh_c": 1.0, "nad_c": -1.0}, 0.0, 50.0, "GLS", "glutaminolysis"),
        # Oxidative phosphorylation (P/O proxy: 2.5 ATP per NADH)
        Reaction("OXPHOS", "Oxidative phosphorylation", {"nadh_c": -1.0, "o2_c": -0.5, "adp_c": -2.5, "nad_c": 1.0, "atp_c": 2.5}, 0.0, 200.0, "(NDUFA1 and COX4I1)", "oxphos"),
        # Signaling / maintenance demand
        Reaction("ATPM", "ATP maintenance", {"atp_c": -1.0, "adp_c": 1.0}, lower_bound=4.0, upper_bound=100.0, gpr="", pathway="maintenance"),
        # Biomass synthesis (consumes ATP, ribose/PPP precursor, acetyl-CoA, OAA)
        Reaction("BIOMASS", "Cell biomass synthesis", {"atp_c": -10.0, "r5p_c": -0.5, "accoa_c": -0.5, "oaa_c": -0.2, "adp_c": 10.0}, lower_bound=0.0, upper_bound=100.0, gpr="(KRAS or MYC or AKT1)", pathway="biomass"),
    ]
    return MetabolicModel(
        model_id="asclepia_human_core_v0.4",
        name="ASCLEPIA Core Human Central Carbon Metabolism",
        reactions=rxns,
        objective_reaction_id="BIOMASS",
        description="Compact stoichiometric reference model for offline FBA, FVA, and GPR knockout testing (not a replacement for Human-GEM/Recon3D).",
    )


def solve_fba(
    model: MetabolicModel,
    *,
    objective_reaction_id: str | None = None,
    bound_overrides: dict[str, tuple[float | None, float | None]] | None = None,
    knockout_genes: list[str] | None = None,
    sense: str = "max",
) -> dict[str, Any]:
    """Solve steady-state Flux Balance Analysis (S * v = 0) via SciPy HiGHS LP solver."""
    S = model.stoichiometric_matrix()
    n_met, n_rxn = S.shape
    obj_id = objective_reaction_id or model.objective_reaction_id
    rxn_idx = {r.reaction_id: j for j, r in enumerate(model.reactions)}
    if obj_id not in rxn_idx:
        raise ValueError(f"Objective reaction '{obj_id}' not found in model.")

    c = np.zeros(n_rxn, dtype=np.float64)
    c[rxn_idx[obj_id]] = -1.0 if sense == "max" else 1.0

    ko_set = {g.upper() for g in (knockout_genes or [])}
    overrides = bound_overrides or {}
    bounds: list[tuple[float, float]] = []
    disabled_reactions: list[str] = []
    for r in model.reactions:
        lb, ub = r.lower_bound, r.upper_bound
        if r.reaction_id in overrides:
            ov_lb, ov_ub = overrides[r.reaction_id]
            if ov_lb is not None:
                lb = float(ov_lb)
            if ov_ub is not None:
                ub = float(ov_ub)
        if ko_set and not evaluate_gpr(r.gpr, ko_set):
            lb, ub = 0.0, 0.0
            disabled_reactions.append(r.reaction_id)
        bounds.append((lb, ub))

    res = linprog(c, A_eq=S, b_eq=np.zeros(n_met), bounds=bounds, method="highs")
    if not res.success:
        return {
            "status": "infeasible",
            "objective_reaction": obj_id,
            "objective_value": 0.0,
            "fluxes": {r.reaction_id: 0.0 for r in model.reactions},
            "disabled_reactions": disabled_reactions,
            "mass_balance_max_residual": 0.0,
        }
    v = res.x
    residual = float(np.max(np.abs(S @ v)))
    obj_val = float(v[rxn_idx[obj_id]])
    return {
        "status": "optimal",
        "objective_reaction": obj_id,
        "objective_value": round(obj_val, 6),
        "fluxes": {r.reaction_id: round(float(v[j]), 6) for j, r in enumerate(model.reactions)},
        "disabled_reactions": disabled_reactions,
        "mass_balance_max_residual": float(f"{residual:.2e}"),
    }


def flux_variability_analysis(
    model: MetabolicModel,
    *,
    fraction_of_optimum: float = 0.9,
    reaction_ids: list[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute min/max feasible flux bounds near optimal growth."""
    base = solve_fba(model)
    if base["status"] != "optimal":
        return {}
    opt = base["objective_value"]
    targets = reaction_ids or [r.reaction_id for r in model.reactions]
    fva: dict[str, dict[str, float]] = {}
    ov = {model.objective_reaction_id: (opt * fraction_of_optimum, None)}
    for rid in targets:
        rmin = solve_fba(model, objective_reaction_id=rid, bound_overrides=ov, sense="min")
        rmax = solve_fba(model, objective_reaction_id=rid, bound_overrides=ov, sense="max")
        fva[rid] = {
            "min": rmin["objective_value"] if rmin["status"] == "optimal" else 0.0,
            "max": rmax["objective_value"] if rmax["status"] == "optimal" else 0.0,
        }
    return fva


def compare_knockout(model: MetabolicModel, knockout_genes: list[str]) -> dict[str, Any]:
    """Compare wild-type FBA fluxes against a GPR gene knockout perturbation."""
    wt = solve_fba(model)
    ko = solve_fba(model, knockout_genes=knockout_genes)
    wt_obj = wt["objective_value"]
    ko_obj = ko["objective_value"]
    ratio = (ko_obj / wt_obj) if wt_obj > 1e-9 else 0.0
    deltas = {
        rid: round(ko["fluxes"][rid] - wt["fluxes"][rid], 6)
        for rid in wt["fluxes"]
        if abs(ko["fluxes"][rid] - wt["fluxes"][rid]) > 1e-6
    }
    return {
        "knockout_genes": [g.upper() for g in knockout_genes],
        "wt_status": wt["status"],
        "ko_status": ko["status"],
        "wt_objective": wt_obj,
        "ko_objective": ko_obj,
        "relative_fitness": round(ratio, 4),
        "essential_under_model": ko["status"] != "optimal" or ratio < 0.05,
        "disabled_reactions": ko["disabled_reactions"],
        "flux_deltas": deltas,
        "wt_fluxes": wt["fluxes"],
        "ko_fluxes": ko["fluxes"],
    }
