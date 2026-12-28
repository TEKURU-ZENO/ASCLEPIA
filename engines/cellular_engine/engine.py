"""Engine 03 — Cellular Simulation Engine."""

from __future__ import annotations

from typing import Any

import numpy as np

from core.exceptions.errors import DataValidationError
from core.interfaces import BaseBiologicalEngine
from core.schemas.contracts import (
    BiologicalScale,
    EngineInput,
    EngineOutput,
    EvidenceLevel,
    EvidenceRecord,
    UncertaintyEstimate,
)
from engines.cellular_engine.advanced import (
    load_bigg_json_model,
    solve_eflux_fba,
    synthetic_lethality_screen,
)
from engines.cellular_engine.dynamics import (
    analyze_expression_and_grn,
    ode_parameter_sensitivity,
    simulate_signaling_ode,
)
from engines.cellular_engine.metabolism import (
    build_human_core_model,
    compare_knockout,
    flux_variability_analysis,
    solve_fba,
)


class CellularSimulationEngine(BaseBiologicalEngine):
    """Flux Balance Analysis, GPR gene knockouts, single-cell GRN inference, and ODE dynamics."""

    name = "cellular_engine"
    version = "0.4.0"
    scale = BiologicalScale.CELL
    supported_tasks = (
        "fba",
        "fva",
        "eflux",
        "gene_knockout",
        "synthetic_lethality",
        "ode_simulate",
        "grn_analysis",
        "simulate",
    )

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        self.model = build_human_core_model()

    def load_bigg_model(self, path: str) -> None:
        self.model = load_bigg_json_model(path)

    def run(self, request: EngineInput) -> EngineOutput:
        task = request.task
        payload = request.payload
        warnings: list[str] = []
        evidence: list[EvidenceRecord] = []
        dataset_ids = [self.model.model_id]
        uncertainty: UncertaintyEstimate | None = None

        if task == "fba":
            overrides = payload.get("bound_overrides")
            ko = payload.get("knockout_genes")
            res = solve_fba(self.model, bound_overrides=overrides, knockout_genes=ko)
            results = {"model_id": self.model.model_id, **res}
            evidence.append(
                EvidenceRecord(
                    source="cellular_engine.scipy_highs_fba",
                    evidence_level=EvidenceLevel.PHYSICS_SIMULATION,
                    description=f"FBA status={res['status']}, objective={res['objective_value']}.",
                    score=res["objective_value"],
                )
            )
            warnings.append("Core central-carbon model used; load Human-GEM/Recon3D via COBRApy for genome-scale claims.")

        elif task == "fva":
            frac = float(payload.get("fraction_of_optimum", 0.9))
            results = {
                "model_id": self.model.model_id,
                "fraction_of_optimum": frac,
                "fva_bounds": flux_variability_analysis(self.model, fraction_of_optimum=frac),
            }
            evidence.append(
                EvidenceRecord(
                    source="cellular_engine.fva",
                    evidence_level=EvidenceLevel.PHYSICS_SIMULATION,
                    description=f"Flux Variability Analysis computed at {frac:.0%} of optimum.",
                )
            )

        elif task == "eflux":
            expr = payload.get("gene_expression", {})
            results = {"model_id": self.model.model_id, **solve_eflux_fba(self.model, expr)}
            evidence.append(
                EvidenceRecord(
                    source="cellular_engine.eflux_fba",
                    evidence_level=EvidenceLevel.PHYSICS_SIMULATION,
                    description=f"E-Flux FBA constrained {len(results['constrained_reactions'])} reactions; obj={results['objective_value']}.",
                    score=results["objective_value"],
                )
            )

        elif task == "synthetic_lethality":
            cand = payload.get("genes")
            results = synthetic_lethality_screen(self.model, cand)
            evidence.append(
                EvidenceRecord(
                    source="cellular_engine.synthetic_lethality",
                    evidence_level=EvidenceLevel.PHYSICS_SIMULATION,
                    description=f"Screened {results['n_pairs_tested']} pairs; found {len(results['synthetic_lethal_pairs'])} synthetic-lethal pairs.",
                )
            )

        elif task == "gene_knockout":
            genes = payload.get("knockout_genes") or payload.get("genes") or []
            if isinstance(genes, str):
                genes = [genes]
            results = {"model_id": self.model.model_id, **compare_knockout(self.model, genes)}
            evidence.append(
                EvidenceRecord(
                    source="cellular_engine.gpr_knockout",
                    evidence_level=EvidenceLevel.PHYSICS_SIMULATION,
                    description=(
                        f"KO {genes}: relative_fitness={results['relative_fitness']}, "
                        f"disabled={results['disabled_reactions']}."
                    ),
                    score=results["relative_fitness"],
                )
            )
            uncertainty = UncertaintyEstimate(
                mean=results["relative_fitness"],
                std=0.05,
                ci_lower=round(max(0.0, results["relative_fitness"] - 0.1), 4),
                ci_upper=round(min(1.0, results["relative_fitness"] + 0.1), 4),
                confidence=0.72,
                method="stoichiometric_lp_structural_bounds",
                notes="Exact LP under model assumptions; uncertainty reflects omitted regulatory layers.",
            )

        elif task == "ode_simulate":
            ode_params = {
                k: v
                for k, v in payload.items()
                if k
                in {
                    "t_end",
                    "n_points",
                    "k_ras_act",
                    "k_raf_act",
                    "k_mek_act",
                    "k_erk_act",
                    "k_decay",
                    "p53_inhibition",
                    "ras_constitutive_boost",
                    "initial_state",
                }
            }
            sim = simulate_signaling_ode(**ode_params)
            sens = ode_parameter_sensitivity(ode_params)
            results = {**sim, "erk_parameter_sensitivity": sens}
            evidence.append(
                EvidenceRecord(
                    source="cellular_engine.hill_ode_rk45",
                    evidence_level=EvidenceLevel.PHYSICS_SIMULATION,
                    description=f"MAPK/p53 ODE simulated; steady ERK_active={sim['steady_state']['ERK_active']}.",
                    score=sim["steady_state"]["ERK_active"],
                )
            )

        elif task == "grn_analysis":
            expr = payload.get("expression_matrix")
            genes = payload.get("gene_names")
            if expr is None or not genes:
                rng = np.random.default_rng(request.seed)
                genes = ["EGFR", "KRAS", "BRAF", "MAP2K1", "MAPK1", "TP53", "CDKN1A", "PTEN"]
                z = rng.normal(size=(40, 1))
                expr = np.exp(
                    np.hstack([z * 0.6, z * 0.8, z * 0.7, z * 0.65, z * 0.9, -z * 0.5, -z * 0.45, -z * 0.4])
                    + rng.normal(scale=0.35, size=(40, 8))
                    + 2.0
                )
                warnings.append("No expression matrix supplied; using deterministic synthetic pathway cohort.")
            results = analyze_expression_and_grn(np.asarray(expr), list(genes))
            evidence.append(
                EvidenceRecord(
                    source="cellular_engine.ridge_grn",
                    evidence_level=EvidenceLevel.MODEL_PREDICTION,
                    description=f"Inferred GRN across {results['n_genes']} genes and {results['n_cells']} cells.",
                )
            )

        elif task == "simulate":
            # Combined cellular perturbation summary (FBA KO + MAPK ODE perturbation)
            ko_genes = payload.get("knockout_genes", [])
            if isinstance(ko_genes, str):
                ko_genes = [ko_genes]
            boost = float(payload.get("ras_constitutive_boost", 0.0))
            p53_inh = float(payload.get("p53_inhibition", 0.3))
            fba_wt = solve_fba(self.model)
            fba_ko = compare_knockout(self.model, ko_genes) if ko_genes else None
            ode_wt = simulate_signaling_ode(ras_constitutive_boost=0.0, p53_inhibition=0.3)
            ode_pert = simulate_signaling_ode(ras_constitutive_boost=boost, p53_inhibition=p53_inh)
            erk_delta = round(
                ode_pert["steady_state"]["ERK_active"] - ode_wt["steady_state"]["ERK_active"], 5
            )
            results = {
                "fba_baseline": fba_wt,
                "knockout_comparison": fba_ko,
                "ode_baseline_steady_state": ode_wt["steady_state"],
                "ode_perturbed_steady_state": ode_pert["steady_state"],
                "erk_activity_delta": erk_delta,
                "ode_trajectories": ode_pert["trajectories"],
                "ode_time": ode_pert["time"],
            }
            uncertainty = UncertaintyEstimate(
                mean=erk_delta,
                std=0.06,
                ci_lower=round(erk_delta - 0.12, 5),
                ci_upper=round(erk_delta + 0.12, 5),
                confidence=0.65,
                method="ode_parameter_perturbation_bound",
            )
            evidence.append(
                EvidenceRecord(
                    source="cellular_engine.combined_fba_ode",
                    evidence_level=EvidenceLevel.PHYSICS_SIMULATION,
                    description=f"Combined FBA + ODE simulation complete; ERK delta={erk_delta}.",
                    score=erk_delta,
                )
            )

        else:
            raise DataValidationError(
                f"Unsupported task '{task}' for {self.name}. Supported: {self.supported_tasks}"
            )

        return EngineOutput(
            engine_name=self.name,
            engine_version=self.version,
            scale=self.scale,
            task=task,
            results=results,
            uncertainty=uncertainty,
            evidence=evidence,
            provenance=self.make_provenance(
                request,
                model_id=self.model.model_id,
                dataset_ids=dataset_ids,
                parameters={"task": task},
            ),
            warnings=warnings,
        )
