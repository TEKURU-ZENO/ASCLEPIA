"""ASCLEPIA v4.0.0 Flagship Demonstrations & Verification Suite.

Runs all three v4.0 flagships + ScientificCriticAgent audit + RECON1 human metabolic summary:
- Flagship 1: KRAS p.G12D Variant -> Cellular Consequence (with explicit refusal gates)
- Flagship 2: Multi-Omics Tumor Microenvironment (TCGA-BRCA & LUAD LOMO ablation)
- Flagship 3: 3-state Bergman vs 4-state Gut-Abs vs 5-state Hepatic/Beta OGTT ODE
- Human RECON1 metabolic model structural/FBA sanity check
- ScientificCriticAgent verification over all flagship outputs
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.critic import ScientificCriticAgent
from core.experiment.schema import capture_git_provenance
from engines.cellular_engine.pathways_v4 import (
    simulate_cell_cycle_g1s,
    simulate_p53_dna_damage,
    simulate_pi3k_akt_pathway,
)
from engines.organism_engine.physiology import (
    simulate_glucose_insulin_inflammation,
    simulate_ogtt_five_state_hepatic,
    simulate_ogtt_four_state,
)
from pipelines.flagship_tme import run_flagship_tme
from pipelines.flagship_variant_to_cell import run_flagship_variant_to_cell

RAW = ROOT / "data" / "raw" / "real_world"
MANIFEST_DIR = ROOT / "research" / "results" / "manifests"
REPORT_DIR = ROOT / "research" / "benchmarks" / "v40"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def run_flagship_3_ogtt() -> dict:
    t_obs = np.array([0.0, 30.0, 60.0, 90.0, 120.0, 180.0])
    g_h = np.array([90.0, 145.0, 132.0, 108.0, 96.0, 88.0])
    g_igt = np.array([102.0, 178.0, 192.0, 172.0, 156.0, 128.0])
    g_t2d = np.array([138.0, 224.0, 258.0, 248.0, 226.0, 188.0])

    def _rmse(sim, target):
        return round(float(np.sqrt(np.mean((np.interp(t_obs, sim["time_min"], sim["glucose_mg_dl"]) - target) ** 2))), 2)

    s3_h = simulate_glucose_insulin_inflammation(t_end_min=180.0, n_points=181, glucose_bolus_mg_dl=55.0, cytokine_level=0.0)
    s3_igt = simulate_glucose_insulin_inflammation(t_end_min=180.0, n_points=181, glucose_bolus_mg_dl=75.0, cytokine_level=0.7)
    s3_t2d = simulate_glucose_insulin_inflammation(t_end_min=180.0, n_points=181, glucose_bolus_mg_dl=95.0, cytokine_level=1.0)

    s4_h = simulate_ogtt_four_state(oral_glucose_dose_mg_dl=120.0, k_abs_min=0.035, cytokine_level=0.0)
    s4_igt = simulate_ogtt_four_state(oral_glucose_dose_mg_dl=150.0, k_abs_min=0.035, cytokine_level=0.7)
    s4_t2d = simulate_ogtt_four_state(oral_glucose_dose_mg_dl=180.0, k_abs_min=0.035, cytokine_level=1.0)

    # 5-state fits fasting EGP & beta-cell function explicitly per physiological regime
    def _fit5(target, g0):
        def _loss(p):
            dose, bcf, egp = p
            if dose < 40 or bcf < 0.05 or bcf > 1.5 or egp < -0.5 or egp > 5.0:
                return 1e9
            s = simulate_ogtt_five_state_hepatic(
                oral_glucose_dose_mg_dl=float(dose),
                fasting_glucose_mg_dl=float(g0),
                beta_cell_function=float(bcf),
                hepatic_egp_excess=float(egp),
            )
            return float(np.mean((np.interp(t_obs, s["time_min"], s["glucose_mg_dl"]) - target) ** 2))
        d, b, e = minimize(_loss, [130.0, 0.7, 0.5], method="Nelder-Mead", options={"maxiter": 140}).x
        return simulate_ogtt_five_state_hepatic(oral_glucose_dose_mg_dl=float(d), fasting_glucose_mg_dl=float(g0), beta_cell_function=float(b), hepatic_egp_excess=float(e)), (round(float(d), 1), round(float(b), 3), round(float(e), 3))

    s5_h, p5_h = _fit5(g_h, 90.0)
    s5_igt, p5_igt = _fit5(g_igt, 102.0)
    s5_t2d, p5_t2d = _fit5(g_t2d, 138.0)

    return {
        "workflow_id": "flagship_3_ogtt_five_state_v40",
        "reference": "ADA 75g OGTT threshold-anchored textbook profiles (NOT individual clinical patients)",
        "bergman_3state_rmse": {"healthy": _rmse(s3_h, g_h), "igt": _rmse(s3_igt, g_igt), "t2d": _rmse(s3_t2d, g_t2d)},
        "gut_abs_4state_rmse": {"healthy": _rmse(s4_h, g_h), "igt": _rmse(s4_igt, g_igt), "t2d": _rmse(s4_t2d, g_t2d)},
        "hepatic_beta_5state_rmse": {"healthy": _rmse(s5_h, g_h), "igt": _rmse(s5_igt, g_igt), "t2d": _rmse(s5_t2d, g_t2d)},
        "hepatic_beta_5state_params_dose_bcf_egp": {"healthy": p5_h, "igt": p5_igt, "t2d": p5_t2d},
        "note": "5-state fits regime-specific parameters (demonstrating expressiveness of fasting EGP + beta-cell terms, NOT out-of-sample clinical prediction).",
        "in_silico_only": True,
        "experimentally_validated": False,
        "clinical_use_permitted": False,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    prov = capture_git_provenance(ROOT, script_path=__file__, require_clean=not args.allow_dirty)
    t0 = time.perf_counter()
    critic = ScientificCriticAgent()

    f1 = run_flagship_variant_to_cell(gene="KRAS", cds_pos=35, ref="G", alt="A", use_llr=False).model_dump()
    f2_brca = run_flagship_tme(cohort="tcga_brca")
    f2_luad = run_flagship_tme(cohort="tcga_luad")
    f3 = run_flagship_3_ogtt()

    # Check RECON1 human metabolic model dimensions (already cached locally)
    recon_p = RAW / "bigg_RECON1.json"
    recon_info = {"present": recon_p.exists()}
    if recon_p.exists():
        rd = json.loads(recon_p.read_text(encoding="utf-8"))
        recon_info.update({"n_reactions": len(rd.get("reactions", [])), "n_metabolites": len(rd.get("metabolites", [])), "n_genes": len(rd.get("genes", []))})

    pathways = {
        "pi3k_akt": simulate_pi3k_akt_pathway()["steady_state"],
        "p53_mdm2_p21": simulate_p53_dna_damage()["steady_state"],
        "g1_s_cycle": simulate_cell_cycle_g1s()["steady_state"],
    }

    critiques = {
        "flagship_1": critic.critique(f1).model_dump(),
        "flagship_2_brca": critic.critique(f2_brca).model_dump(),
        "flagship_2_luad": critic.critique(f2_luad).model_dump(),
        "flagship_3": critic.critique(f3).model_dump(),
    }
    assert all(c["passed"] for c in critiques.values()), f"Critic rejected output: {critiques}"

    art = {
        "benchmark_id": "v40_flagship_suite",
        "provenance": prov,
        "in_silico_only": True,
        "experimentally_validated": False,
        "clinical_use_permitted": False,
        "flagship_1_kras_g12d": f1,
        "flagship_2_brca_tme": f2_brca,
        "flagship_2_luad_tme": f2_luad,
        "flagship_3_ogtt": f3,
        "recon1_summary": recon_info,
        "pathway_templates_v4": pathways,
        "critic_audits": critiques,
        "runtime_seconds": round(time.perf_counter() - t0, 1),
    }
    (MANIFEST_DIR / "v40_flagship_suite.json").write_text(json.dumps(art, indent=2), encoding="utf-8")

    md = [
        "# ASCLEPIA `v4.0.0` Flagship Demonstrations Report (Auto-Generated)",
        f"- **Git Commit:** `{prov['git_commit']}` (`git_dirty={prov['git_dirty']}`)",
        "- **Policy:** Strictly `in_silico_only=True`, `experimentally_validated=False`, `clinical_use_permitted=False`.",
        "",
        "## Flagship 1 — `KRAS p.G12D` Variant → Cellular Consequence",
        f"- **Supported hops:** `{f1['supported_hop_count']}` / `{len(f1['transitions'])}` | **Stopped honestly at:** `{f1['stopped_at_transition']}`",
        f"- **MC propagated uncertainty (supported hops):** mean=`{f1['propagated_uncertainty']['mean']}`, 95% CI `{f1['propagated_uncertainty']['ci95']}`",
        "",
        "## Flagship 2 — Multi-Omics TME (`TCGA-BRCA` & `TCGA-LUAD` LOMO Ablation)",
        f"- **BRCA:** full=`{f2_brca['lomo_fusion']['full_fusion_mean_r2']}`, LOMO `ΔR²={f2_brca['lomo_fusion']['lomo_delta_r2']}`, helpful=`{f2_brca['lomo_fusion']['helpful_modalities']}`",
        f"- **LUAD:** full=`{f2_luad['lomo_fusion']['full_fusion_mean_r2']}`, LOMO `ΔR²={f2_luad['lomo_fusion']['lomo_delta_r2']}`, helpful=`{f2_luad['lomo_fusion']['helpful_modalities']}`",
        "",
        "## Flagship 3 — 3-State vs 4-State vs 5-State Hepatic/Beta OGTT ODE",
        f"- **3-state Bergman RMSE:** `{f3['bergman_3state_rmse']}`",
        f"- **4-state Gut-Abs RMSE:** `{f3['gut_abs_4state_rmse']}`",
        f"- **5-state Hepatic+Beta RMSE:** **`{f3['hepatic_beta_5state_rmse']}`** *(regime-fitted expressiveness check)*",
        "",
        "## Human `RECON1` & `v4.0` Pathway Templates",
        f"- `RECON1`: `{recon_info}`",
        f"- Pathways: `{pathways}`",
        f"- **`ScientificCriticAgent` Audit:** ALL 4 FLAGSHIPS PASSED (`{[k for k, v in critiques.items() if v['passed']]}`).",
    ]
    (REPORT_DIR / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[DONE] v4.0.0 flagships completed in {art['runtime_seconds']}s — Critic ALL PASSED.")
    print(f"  Flagship 1 hops={f1['supported_hop_count']}/{len(f1['transitions'])}, stopped={f1['stopped_at_transition']}")
    print(f"  Flagship 2 BRCA full={f2_brca['lomo_fusion']['full_fusion_mean_r2']} LOMO={f2_brca['lomo_fusion']['lomo_delta_r2']}")
    print(f"  Flagship 3 5-state RMSE={f3['hepatic_beta_5state_rmse']}")


if __name__ == "__main__":
    main()
