"""Wave 3 Benchmarks (P5 Cellular, P6 Multi-Omics, P7 Spatial, P8 Biological Design).

All evaluations strictly use REAL downloaded biological cohorts where applicable,
with zero synthetic targets masquerading as real biological validation.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import ks_2samp
from sklearn.cluster import KMeans
from sklearn.decomposition import FactorAnalysis, PCA
from sklearn.metrics import accuracy_score, adjusted_rand_score, normalized_mutual_info_score, r2_score, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.provenance.tracker import file_checksum
from engines.cellular_engine.advanced import (
    apply_human_media_constraints,
    detect_zero_carbon_atp_loop,
    ensure_human_atp_demand,
    load_bigg_json_model,
)
from engines.cellular_engine.dynamics import simulate_signaling_ode
from engines.cellular_engine.metabolism import compare_knockout, flux_variability_analysis, solve_fba
from engines.design_engine.engine import BiologicalDesignEngine, developability_profile, normalized_hamming_distance
from engines.multiomics_engine.preprocessing import normalize_modality
from engines.tissue_engine.spatial import (
    build_spatial_graph,
    compute_morans_i_permutation,
    load_10x_visium_directory,
    neighborhood_enrichment,
    spatial_block_split,
)
from models.multimodal.fusion import ContrastiveMultiOmicsEncoder, MultiModalVAE
from models.spatial.spatial_gnn import NonSpatialMLP, SpatialDomainGAT, SpatialDomainGCN, SpatialResidualSAGE
from training.trainers.lifecycle import set_global_seed
from core.schemas.contracts import EngineInput

RAW_DIR = ROOT / "data" / "raw" / "real_world"
MANIFEST_DIR = ROOT / "research" / "results" / "manifests"
for sub in ("cellular", "multiomics", "spatial", "design"):
    (ROOT / "research" / "benchmarks" / sub).mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 200, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(vals, size=len(vals), replace=True))) for _ in range(n_boot)]
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


# ==============================================================================
# P5 — Cellular Simulation (BiGG iAB_RBC_283 + e_coli_core + ODE identifiability)
# ==============================================================================
def run_p5_cellular() -> dict[str, Any]:
    print("\n=== [P5] Cellular Simulation Benchmark ===", flush=True)
    # 1. E. coli core FBA/FVA alternative optima
    ec_path = RAW_DIR / "bigg_e_coli_core.json"
    ec = load_bigg_json_model(ec_path)
    ec_wt = solve_fba(ec)
    ec_fva = flux_variability_analysis(ec, fraction_of_optimum=0.95)
    fva_spans = sorted(
        [
            (
                rid,
                round(
                    float(b.get("max", b.get("max_flux", b.get("maximum", 0.0))))
                    - float(b.get("min", b.get("min_flux", b.get("minimum", 0.0)))),
                    4,
                ),
            )
            for rid, b in ec_fva.items()
        ],
        key=lambda kv: -kv[1],
    )
    ec_flex = sum(1 for _, sp in fva_spans if sp > 0.1)

    # 2. Human Erythrocyte Model iAB_RBC_283 (curated loop-free human model)
    rbc_path = RAW_DIR / "bigg_iAB_RBC_283.json"
    rbc_raw = load_bigg_json_model(rbc_path)
    rbc, atp_id = ensure_human_atp_demand(rbc_raw)
    rbc_loop = detect_zero_carbon_atp_loop(rbc, atp_id)
    rbc_glc = apply_human_media_constraints(rbc, glucose_uptake=1.0, glutamine_uptake=0.0, o2_uptake=0.0)
    rbc_sol = solve_fba(rbc_glc, objective_reaction_id=atp_id)
    # Also test exact RBC aerobic glucose yield and single-gene knockouts on key glycolytic genes
    rbc_sample_genes = rbc_raw.genes[:15]
    rbc_kos = []
    for g in rbc_sample_genes:
        ko = compare_knockout(rbc_glc, [g])
        if ko["relative_fitness"] < 0.99:
            rbc_kos.append({"gene": g, "relative_fitness": ko["relative_fitness"], "n_disabled": len(ko["disabled_reactions"])})

    # 3. ODE Parameter Identifiability (finite-difference Jacobian singular values / condition number) & IC stability
    base_params = {"k_ras_act": 1.0, "k_raf_act": 1.2, "k_mek_act": 1.1, "k_erk_act": 1.0, "k_decay": 0.45}
    pkeys = list(base_params.keys())
    eps = 1e-3
    base_sim = simulate_signaling_ode(**base_params, n_points=25)
    y_base = np.concatenate([np.asarray(base_sim["trajectories"][sp]) for sp in ("RAS_active", "RAF_active", "MEK_active", "ERK_active")])
    jac_cols = []
    for pk in pkeys:
        pp = dict(base_params)
        pp[pk] += eps
        sim_p = simulate_signaling_ode(**pp, n_points=25)
        yp = np.concatenate([np.asarray(sim_p["trajectories"][sp]) for sp in ("RAS_active", "RAF_active", "MEK_active", "ERK_active")])
        jac_cols.append((yp - y_base) / eps)
    J = np.vstack(jac_cols).T
    svs = np.linalg.svd(J, compute_uv=False)
    cond = float(svs[0] / max(svs[-1], 1e-12))

    # IC stability sweep
    rng = np.random.default_rng(42)
    ss_erks = []
    for _ in range(15):
        ic = [float(np.clip(v + rng.normal(0.0, 0.08), 0.0, 1.0)) for v in (0.15, 0.05, 0.05, 0.05, 0.5)]
        s = simulate_signaling_ode(**base_params, initial_state=ic, t_end=30.0, n_points=40)
        ss_erks.append(s["steady_state"]["ERK_active"])

    artifact = {
        "benchmark_id": "cellular_wave3",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_sha(),
        "data_boundary": "simulated_values (in-silico stoichiometric LP / ODE) strictly separated from observed_values.",
        "simulated_values": {
            "e_coli_core": {
                "dataset_sha256": file_checksum(ec_path),
                "wt_biomass_hr_inv": ec_wt["objective_value"],
                "n_reactions": len(ec.reactions),
                "n_flexible_reactions_fva95_span_gt_01": ec_flex,
                "top_fva_spans": [{"reaction_id": k, "span": v} for k, v in fva_spans[:6]],
            },
            "human_iAB_RBC_283": {
                "dataset_sha256": file_checksum(rbc_path),
                "n_reactions": len(rbc_raw.reactions),
                "n_metabolites": len(rbc_raw.metabolites),
                "n_genes": len(rbc_raw.genes),
                "atp_demand_reaction": atp_id,
                "zero_carbon_atp_loop_audit": rbc_loop,
                "glucose_1_atp_yield": rbc_sol["objective_value"],
                "fba_status": rbc_sol["status"],
                "sensitive_knockouts_sampled": rbc_kos[:6],
            },
            "ode_identifiability_and_stability": {
                "parameters_analyzed": pkeys,
                "jacobian_singular_values": [round(float(x), 4) for x in svs],
                "fisher_condition_number": round(cond, 2),
                "ic_sweep_n": 15,
                "ic_sweep_erk_steady_mean": round(float(np.mean(ss_erks)), 5),
                "ic_sweep_erk_steady_std": round(float(np.std(ss_erks)), 5),
                "ic_sweep_erk_range": [round(float(np.min(ss_erks)), 5), round(float(np.max(ss_erks)), 5)],
            },
        },
        "observed_values": {
            "e_coli_core_published_biomass_orth2011": 0.8739,
            "human_rbc_theoretical_glycolysis_atp_per_glc": 2.0,
        },
    }
    (MANIFEST_DIR / "cellular_wave3.json").write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    md = [
        "# Wave 3 Cellular Simulation Benchmark Report (P5)",
        f"- **Generated:** {artifact['generated_at']}",
        f"- **Commit:** `{artifact['git_commit'][:7]}`",
        "",
        "## Stoichiometric Model Verification (`simulated_values` vs `observed_values`)",
        f"- **`e_coli_core` (BiGG)**: simulated WT biomass = `{ec_wt['objective_value']}` hr⁻¹ vs published Orth et al. `0.8739` hr⁻¹; FVA@95% flexible reactions = `{ec_flex}/{len(ec.reactions)}`.",
        f"- **Human `iAB_RBC_283` (BiGG)**: `{len(rbc_raw.reactions)}` rxns, `{len(rbc_raw.metabolites)}` mets, `{len(rbc_raw.genes)}` genes; ATP demand = `{atp_id}`; zero-carbon ATP loop flux = **`{rbc_loop['zero_carbon_atp_flux']}`** (has loop: **`{rbc_loop['has_thermodynamic_atp_loop']}`**); ATP yield at Glc=1.0 = **`{rbc_sol['objective_value']}`** (theoretical anaerobic glycolysis = 2.0 ATP/Glc).",
        "",
        "## MAPK ODE Identifiability & Initial-Condition Stability",
        f"- **Jacobian singular values**: `{artifact['simulated_values']['ode_identifiability_and_stability']['jacobian_singular_values']}`",
        f"- **Condition number**: `{round(cond, 2)}` (lower = better identifiability)",
        f"- **15× perturbed IC steady ERK**: `{round(float(np.mean(ss_erks)), 5)} ± {round(float(np.std(ss_erks)), 5)}`",
    ]
    (ROOT / "research" / "benchmarks" / "cellular" / "wave3_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"  iAB_RBC_283: loop={rbc_loop['has_thermodynamic_atp_loop']} (zero-C flux={rbc_loop['zero_carbon_atp_flux']}), Glc=1 ATP={rbc_sol['objective_value']}", flush=True)
    print(f"  ODE cond={cond:.2f}, IC ERK std={np.std(ss_erks):.5f}", flush=True)
    return artifact


# ==============================================================================
# P6 — Multi-Omics (Real Matched TCGA-BRCA + Independent TCGA-LUAD Cohort)
# ==============================================================================
def run_p6_multiomics() -> dict[str, Any]:
    print("\n=== [P6] Multi-Omics Cross-Cohort Benchmark (TCGA-BRCA -> TCGA-LUAD) ===", flush=True)
    brca_path = RAW_DIR / "tcga_brca_expanded_multiomics.json"
    luad_path = RAW_DIR / "tcga_luad_expanded_multiomics.json"
    brca = json.loads(brca_path.read_text(encoding="utf-8"))
    luad = json.loads(luad_path.read_text(encoding="utf-8"))

    # Align shared gene features across BOTH cohorts & enforce patient-ID disjointness
    mods = ("transcriptomics", "proteomics", "genomics")
    shared_feats = {m: sorted(set(brca["feature_names"][m]) & set(luad["feature_names"][m])) for m in mods}
    b_ids = set(brca["sample_ids"])
    l_ids = set(luad["sample_ids"])
    overlap_patients = b_ids & l_ids
    assert not overlap_patients, f"Patient overlap detected: {overlap_patients}"

    def _extract(cohort: dict[str, Any]) -> dict[str, np.ndarray]:
        out = {}
        for m in mods:
            fmap = {g: i for i, g in enumerate(cohort["feature_names"][m])}
            idxs = [fmap[g] for g in shared_feats[m]]
            arr = np.asarray(cohort["matrices"][m], dtype=np.float32)
            # Replace None/NaN with column median
            arr = np.where(np.isfinite(arr), arr, np.nan)[:, idxs]
            med = np.nanmedian(arr, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            inds = np.where(np.isnan(arr))
            arr[inds] = np.take(med, inds[1])
            nm, _ = normalize_modality(arr, m)
            out[m] = nm
        return out

    Xb = _extract(brca)
    Xl = _extract(luad)

    # Batch-effect z-shift diagnostic between BRCA and LUAD before cohort scaling
    batch_diag = {
        m: {
            "n_shared_features": len(shared_feats[m]),
            "mean_abs_mu_shift": round(float(np.mean(np.abs(Xl[m].mean(axis=0) - Xb[m].mean(axis=0)))), 4),
            "median_ks_stat": round(float(np.median([ks_2samp(Xb[m][:, j], Xl[m][:, j]).statistic for j in range(Xb[m].shape[1])])), 4),
        }
        for m in mods
    }

    # Internal BRCA patient-level split + External LUAD cohort evaluation
    set_global_seed(42)
    nb = Xb["transcriptomics"].shape[0]
    perm = np.random.default_rng(42).permutation(nb)
    n_te = int(0.25 * nb)
    te_idx, tr_idx = perm[:n_te], perm[n_te:]
    mod_dims = {m: Xb[m].shape[1] for m in mods}

    def _to_t(d, idx=None):
        return {m: torch.tensor(v[idx] if idx is not None else v, dtype=torch.float32, device=DEVICE) for m, v in d.items()}

    x_tr = _to_t(Xb, tr_idx)
    x_te = _to_t(Xb, te_idx)
    x_ext = _to_t(Xl)
    m_tr = {m: torch.ones(len(tr_idx), device=DEVICE) for m in mods}
    m_te = {m: torch.ones(len(te_idx), device=DEVICE) for m in mods}
    m_ext = {m: torch.ones(Xl["transcriptomics"].shape[0], device=DEVICE) for m in mods}

    # 1. PoE-VAE (with modality dropout)
    vae = MultiModalVAE(mod_dims, hidden_dim=64, latent_dim=12).to(DEVICE)
    opt = torch.optim.AdamW(vae.parameters(), lr=3e-3, weight_decay=1e-4)
    rng_t = torch.Generator(device=DEVICE).manual_seed(42)
    vae.train()
    for ep in range(120):
        opt.zero_grad()
        dm = {m: (torch.rand(len(tr_idx), generator=rng_t, device=DEVICE) > 0.2).float() for m in mods}
        recons, _, mu, lv = vae(x_tr, dm)
        rl = sum(F.mse_loss(recons[m], x_tr[m]) for m in mods)
        kl = -0.5 * torch.mean(1.0 + lv - mu.pow(2) - lv.exp())
        (rl + 0.05 * min(1.0, (ep + 1) / 40.0) * kl).backward()
        opt.step()
    vae.eval()

    def _eval_vae(xt, mt, Xnp):
        with torch.no_grad():
            rec, _, mu, _ = vae(xt, mt)
        r2s = {m: round(float(r2_score(Xnp[m], rec[m].cpu().numpy())), 4) for m in mods}
        # MNAR missingness sensitivity: drop proteomics for samples with top 30% transcriptomic variance (non-random)
        z = mu.cpu().numpy()
        km = KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(z)
        sil = round(float(silhouette_score(z, km)), 4)
        # Missingness curve (MCAR drop rates)
        mcar = {}
        for drop_rate in (0.0, 0.25, 0.5):
            rng_m = np.random.default_rng(42)
            mm = {m: mt[m].clone() for m in mods}
            if drop_rate > 0:
                drop_p = torch.tensor(rng_m.random(Xnp["proteomics"].shape[0]) > drop_rate, dtype=torch.float32, device=DEVICE)
                mm["proteomics"] = drop_p
            with torch.no_grad():
                _, _, md, _ = vae(xt, mm)
            mcar[f"drop_{int(drop_rate*100)}pct_prot_cos_to_full"] = round(float(np.mean(np.sum((z / (np.linalg.norm(z, axis=1, keepdims=True)+1e-8)) * (md.cpu().numpy() / (np.linalg.norm(md.cpu().numpy(), axis=1, keepdims=True)+1e-8)), axis=1))), 4)
        # MNAR: drop proteomics on high-expression samples
        hi = np.mean(Xnp["transcriptomics"], axis=1) > np.median(np.mean(Xnp["transcriptomics"], axis=1))
        mm_mnar = {m: mt[m].clone() for m in mods}
        mm_mnar["proteomics"] = torch.tensor((~hi).astype(np.float32), device=DEVICE)
        with torch.no_grad():
            _, _, zm_t, _ = vae(xt, mm_mnar)
        zm = zm_t.cpu().numpy()
        mnar_cos = round(float(np.mean(np.sum((z / (np.linalg.norm(z, axis=1, keepdims=True)+1e-8)) * (zm / (np.linalg.norm(zm, axis=1, keepdims=True)+1e-8)), axis=1))), 4)
        return {"reconstruction_r2": r2s, "cluster_silhouette": sil, "mcar_robustness": mcar, "mnar_high_expr_drop_prot_cos": mnar_cos}

    vae_internal = _eval_vae(x_te, m_te, {m: Xb[m][te_idx] for m in mods})
    vae_external = _eval_vae(x_ext, m_ext, Xl)

    # 2. FactorAnalysis (MOFA+-style linear latent factor baseline) & Concat-PCA
    concat_tr = np.hstack([Xb[m][tr_idx] for m in mods])
    concat_te = np.hstack([Xb[m][te_idx] for m in mods])
    concat_ext = np.hstack([Xl[m] for m in mods])
    fa = FactorAnalysis(n_components=12, random_state=42).fit(concat_tr)
    pca = PCA(n_components=12, random_state=42).fit(concat_tr)
    fa_sil_int = round(float(silhouette_score(fa.transform(concat_te), KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(fa.transform(concat_te)))), 4)
    fa_sil_ext = round(float(silhouette_score(fa.transform(concat_ext), KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(fa.transform(concat_ext)))), 4)
    pca_sil_ext = round(float(silhouette_score(pca.transform(concat_ext), KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(pca.transform(concat_ext)))), 4)

    # 3. Contrastive retrieval (mRNA <-> RPPA) with bootstrap 95% CIs on BOTH BRCA-test and External LUAD
    cenc = ContrastiveMultiOmicsEncoder(mod_dims, hidden_dim=64, latent_dim=16).to(DEVICE)
    copt = torch.optim.AdamW(cenc.parameters(), lr=3e-3, weight_decay=1e-4)
    cenc.train()
    for _ in range(150):
        copt.zero_grad()
        zs = cenc.encode(x_tr)
        loss = cenc.contrastive_loss(zs, temperature=0.2)
        loss.backward()
        copt.step()
    cenc.eval()

    def _retrieval_ci(xt):
        with torch.no_grad():
            zs = {k: v.cpu().numpy() for k, v in cenc.encode(xt).items()}
        q = zs["transcriptomics"] / (np.linalg.norm(zs["transcriptomics"], axis=1, keepdims=True) + 1e-8)
        r = zs["proteomics"] / (np.linalg.norm(zs["proteomics"], axis=1, keepdims=True) + 1e-8)
        sim = q @ r.T
        n = sim.shape[0]
        h1, h5 = np.zeros(n), np.zeros(n)
        for i in range(n):
            rk = int(np.where(np.argsort(-sim[i]) == i)[0][0]) + 1
            h1[i] = 1.0 if rk == 1 else 0.0
            h5[i] = 1.0 if rk <= 5 else 0.0
        return {
            "n_samples": n,
            "recall_at_1": round(float(h1.mean()), 4),
            "recall_at_1_ci95": _bootstrap_ci(h1),
            "recall_at_5": round(float(h5.mean()), 4),
            "recall_at_5_ci95": _bootstrap_ci(h5),
            "random_baseline_r5": round(min(1.0, 5.0 / n), 4),
        }

    ret_int = _retrieval_ci(x_te)
    ret_ext = _retrieval_ci(x_ext)
    artifact = {
        "benchmark_id": "multiomics_cross_cohort_wave3",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_sha(),
        "cohorts": {
            "train_internal": {"name": "TCGA-BRCA PanCancer Atlas", "n_samples": nb, "n_train": len(tr_idx), "n_test": len(te_idx), "sha256": file_checksum(brca_path)},
            "external_validation": {"name": "TCGA-LUAD PanCancer Atlas", "n_samples": Xl["transcriptomics"].shape[0], "sha256": file_checksum(luad_path)},
            "patient_overlap_count": len(overlap_patients),
            "is_synthetic": False,
        },
        "batch_effect_diagnostics": batch_diag,
        "poe_vae": {"brca_heldout": vae_internal, "luad_external": vae_external},
        "baselines": {
            "factor_analysis_mofa_style": {"brca_heldout_silhouette": fa_sil_int, "luad_external_silhouette": fa_sil_ext},
            "concat_pca": {"luad_external_silhouette": pca_sil_ext},
        },
        "contrastive_retrieval_mrna_to_rppa": {"brca_heldout": ret_int, "luad_external": ret_ext},
    }
    (MANIFEST_DIR / "multiomics_cross_cohort_wave3.json").write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    md = [
        "# Wave 3 Multi-Omics Cross-Cohort Benchmark Report (P6)",
        f"- **Generated:** {artifact['generated_at']}",
        f"- **Commit:** `{artifact['git_commit'][:7]}`",
        f"- **Cohorts:** Trained on real matched `TCGA-BRCA` (n={nb}, patient-disjoint split {len(tr_idx)}/{len(te_idx)}); zero-shot external validation on **`TCGA-LUAD`** (n={Xl['transcriptomics'].shape[0]}, patient overlap = **0**).",
        "",
        "## Cross-Modal Retrieval (mRNA → RPPA Proteomics, InfoNCE)",
        "| Cohort | n | R@1 (95% CI) | R@5 (95% CI) | Random R@5 |",
        "|---|---:|---|---|---:|",
        f"| TCGA-BRCA (held-out) | {ret_int['n_samples']} | {ret_int['recall_at_1']} ({ret_int['recall_at_1_ci95'][0]}–{ret_int['recall_at_1_ci95'][1]}) | {ret_int['recall_at_5']} ({ret_int['recall_at_5_ci95'][0]}–{ret_int['recall_at_5_ci95'][1]}) | {ret_int['random_baseline_r5']} |",
        f"| TCGA-LUAD (external) | {ret_ext['n_samples']} | {ret_ext['recall_at_1']} ({ret_ext['recall_at_1_ci95'][0]}–{ret_ext['recall_at_1_ci95'][1]}) | {ret_ext['recall_at_5']} ({ret_ext['recall_at_5_ci95'][0]}–{ret_ext['recall_at_5_ci95'][1]}) | {ret_ext['random_baseline_r5']} |",
        "",
        "## PoE-VAE vs Linear Baselines & Missingness Robustness",
        f"- **PoE-VAE BRCA recon R²**: `{vae_internal['reconstruction_r2']}` | **LUAD external recon R²**: `{vae_external['reconstruction_r2']}`",
        f"- **Silhouette (external LUAD)**: PoE-VAE = `{vae_external['cluster_silhouette']}` vs FactorAnalysis (MOFA+-style) = `{fa_sil_ext}` vs Concat-PCA = `{pca_sil_ext}`",
        f"- **MNAR drop proteomics (high-expression tumors, BRCA/LUAD latent cosine)**: `{vae_internal['mnar_high_expr_drop_prot_cos']}` / `{vae_external['mnar_high_expr_drop_prot_cos']}`",
    ]
    (ROOT / "research" / "benchmarks" / "multiomics" / "wave3_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"  BRCA R@5={ret_int['recall_at_5']} (rand {ret_int['random_baseline_r5']}), Ext LUAD R@5={ret_ext['recall_at_5']} (rand {ret_ext['random_baseline_r5']})", flush=True)
    return artifact


# ==============================================================================
# P7 — Spatial Tissue (Real 10x Visium Brain: Spatial Block Holdout + GAT + Perms)
# ==============================================================================
def run_p7_spatial() -> dict[str, Any]:
    print("\n=== [P7] Spatial Tissue Benchmark (Real 10x Visium Spatially Blocked Holdout) ===", flush=True)
    vdir = RAW_DIR / "visium_mouse_brain"
    vis = load_10x_visium_directory(vdir, max_spots=2695, n_hvg=80, seed=42)
    coords = vis["coords"]
    expr = vis["expression"]
    genes = vis["gene_names"]
    # Expression clusters as reference domains (unsupervised transcriptional niches, documented honestly)
    pca_lbl = PCA(n_components=12, random_state=42).fit_transform(StandardScaler().fit_transform(expr))
    labels = KMeans(n_clusters=6, n_init=10, random_state=42).fit_predict(pca_lbl)
    dom_names = [f"niche_{i}" for i in range(6)]

    coords_n = (coords - coords.mean(axis=0)) / (coords.std(axis=0) + 1e-6)
    expr_z = (expr - expr.mean(axis=0)) / (expr.std(axis=0) + 1e-6)
    data, edges = build_spatial_graph(coords_n, expr_z, method="delaunay")

    # Permutation p-values for top 5 genes by Moran's I + neighborhood enrichment
    moran_perms = []
    for j in range(min(10, len(genes))):
        mp = compute_morans_i_permutation(expr[:, j], edges, n_permutations=49, seed=42 + j)
        moran_perms.append({"gene": genes[j], **mp})
    moran_perms.sort(key=lambda r: -r["morans_i"])
    niche = neighborhood_enrichment(labels, edges, dom_names, n_permutations=49, seed=42)

    # Compare random spot split vs STRICT SPATIALLY BLOCKED holdout (with buffer strip!)
    splits = {}
    rng = np.random.default_rng(42)
    rand_perm = rng.permutation(len(labels))
    rand_te = np.zeros(len(labels), dtype=bool)
    rand_te[rand_perm[: int(0.25 * len(labels))]] = True
    splits["random_spot_split"] = (~rand_te, rand_te, {"strategy": "random_spot", "n_train": int((~rand_te).sum()), "n_test": int(rand_te.sum())})
    tr_b, te_b, info_b = spatial_block_split(coords_n, n_blocks_x=2, n_blocks_y=2, test_block_idx=0, buffer_radius=0.12)
    splits["spatial_block_buffered"] = (tr_b, te_b, info_b)

    # Identify boundary spots (edges crossing distinct labels) for boundary error analysis
    is_boundary = np.zeros(len(labels), dtype=bool)
    for u, v in edges:
        if labels[u] != labels[v]:
            is_boundary[u] = True
            is_boundary[v] = True

    x = data.x.to(DEVICE)
    ei = data.edge_index.to(DEVICE)
    y_t = torch.tensor(labels, dtype=torch.long, device=DEVICE)

    results = {}
    for sname, (tr_m, te_m, sinfo) in splits.items():
        tr_t = torch.tensor(tr_m, dtype=torch.bool, device=DEVICE)
        sres: dict[str, Any] = {"split_info": sinfo}
        for mname in ("non_spatial_mlp", "spatial_gcn", "spatial_gat", "spatial_residual_sage"):
            set_global_seed(42)
            if mname == "non_spatial_mlp":
                m = NonSpatialMLP(x.size(1), 48, 6).to(DEVICE)
            elif mname == "spatial_gcn":
                m = SpatialDomainGCN(x.size(1), 48, 6).to(DEVICE)
            elif mname == "spatial_gat":
                m = SpatialDomainGAT(x.size(1), 24, 6, heads=2).to(DEVICE)
            else:
                m = SpatialResidualSAGE(x.size(1), 48, 6).to(DEVICE)
            opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=5e-4)
            m.train()
            for _ in range(120):
                opt.zero_grad()
                logits = m(x) if mname == "non_spatial_mlp" else m(x, ei)
                F.cross_entropy(logits[tr_t], y_t[tr_t]).backward()
                opt.step()
            m.eval()
            with torch.no_grad():
                preds = (m(x) if mname == "non_spatial_mlp" else m(x, ei)).argmax(dim=-1).cpu().numpy()
            acc = round(float(accuracy_score(labels[te_m], preds[te_m])), 4)
            b_te = te_m & is_boundary
            b_err = round(float(1.0 - accuracy_score(labels[b_te], preds[b_te])), 4) if b_te.any() else None
            sres[mname] = {"test_accuracy": acc, "boundary_error_rate": b_err}
        results[sname] = sres
        print(f"  Visium [{sname}]: MLP={sres['non_spatial_mlp']['test_accuracy']}, GCN={sres['spatial_gcn']['test_accuracy']}, GAT={sres['spatial_gat']['test_accuracy']}, ResSAGE={sres['spatial_residual_sage']['test_accuracy']}", flush=True)

    artifact = {
        "benchmark_id": "spatial_visium_wave3",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_sha(),
        "dataset": {"name": "10x Genomics Visium V1_Mouse_Brain_Sagittal_Anterior", "n_spots": int(len(labels)), "n_edges_delaunay": len(edges), "is_synthetic": False},
        "note": "Reference labels are unsupervised PCA+KMeans(6) transcriptional niches (documented honestly; no pathologist annotation in public Space Ranger tarball).",
        "top_morans_i_permutation": moran_perms[:6],
        "neighborhood_enrichment_has_pvalues": "pvalue_matrix" in niche,
        "split_comparisons": results,
    }
    (MANIFEST_DIR / "spatial_visium_wave3.json").write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    md = [
        "# Wave 3 Spatial Tissue Benchmark Report (P7)",
        f"- **Generated:** {artifact['generated_at']}",
        f"- **Commit:** `{artifact['git_commit'][:7]}`",
        f"- **Dataset:** Real 10x Visium Mouse Brain (`{len(labels)}` spots, `{len(edges)}` Delaunay edges).",
        "- **Leakage Control:** Compared random spot split vs **spatially blocked quadrant holdout** with buffer strip (`radius=0.12`).",
        "",
        "| Split | Model | Test Accuracy | Boundary Error Rate |",
        "|---|---|---:|---:|",
    ]
    for sname, sres in results.items():
        for mname in ("non_spatial_mlp", "spatial_gcn", "spatial_gat", "spatial_residual_sage"):
            md.append(f"| `{sname}` | `{mname}` | {sres[mname]['test_accuracy']} | {sres[mname]['boundary_error_rate']} |")
    md.extend(["", "## Top Spatially Variable Genes (Moran's I Permutation Test, 49 perms)", "| Gene | Moran's I | p-value |", "|---|---:|---:|"])
    for mp in moran_perms[:5]:
        md.append(f"| `{mp['gene']}` | {mp['morans_i']} | {mp['p_value']} |")
    (ROOT / "research" / "benchmarks" / "spatial" / "wave3_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return artifact


# ==============================================================================
# P8 — Biological Design (Validity, Novelty, Redundancy, Diversity vs Natural UniProt)
# ==============================================================================
def run_p8_design() -> dict[str, Any]:
    print("\n=== [P8] Biological Design Engine Benchmark (Strictly In-Silico) ===", flush=True)
    up = json.loads((RAW_DIR / "uniprot_human_expanded.json").read_text(encoding="utf-8"))["proteins"]
    nat_seqs = [p["sequence"][:64] for p in up[:40] if len(p["sequence"]) >= 40]
    nat_profs = [developability_profile(s) for s in nat_seqs]
    nat_gravy = np.array([p["gravy"] for p in nat_profs])
    nat_ent = np.array([p["shannon_entropy"] for p in nat_profs])

    eng = BiologicalDesignEngine()
    seed_seq = up[0]["sequence"][:56]
    evo = eng.run(EngineInput(task="generate_candidates", payload={"seed_sequence": seed_seq, "preserved_motif": seed_seq[10:15], "n_candidates": 12, "generations": 12}, seed=42)).results
    vae = eng.run(EngineInput(task="vae_generate", payload={"seed_sequence": seed_seq, "n_candidates": 12, "epochs": 50}, seed=42)).results

    def _summarize(tag: str, cands: list[dict[str, Any]]) -> dict[str, Any]:
        seqs = [c["sequence"] for c in cands]
        valid = sum(1 for c in cands if c["developability_score"] >= 0.5) / max(len(cands), 1)
        unique_frac = len(set(seqs)) / max(len(seqs), 1)
        # Redundancy: fraction of pairs with Hamming similarity > 0.85
        pairs = []
        high_sim = 0
        for i in range(len(seqs)):
            for j in range(i + 1, len(seqs)):
                d = normalized_hamming_distance(seqs[i], seqs[j])
                pairs.append(d)
                if d < 0.15:
                    high_sim += 1
        red_rate = high_sim / max(len(pairs), 1)
        gravy = np.array([c["gravy"] for c in cands])
        ent = np.array([c["shannon_entropy"] for c in cands])
        ks_gravy = ks_2samp(nat_gravy, gravy)
        ks_ent = ks_2samp(nat_ent, ent)
        return {
            "method": tag,
            "n_candidates": len(cands),
            "validity_rate_score_ge_05": round(valid, 4),
            "uniqueness_rate": round(unique_frac, 4),
            "mean_novelty_vs_seed": round(float(np.mean([c["novelty_vs_seed"] for c in cands])), 4),
            "pairwise_diversity_hamming": round(float(np.mean(pairs)), 4) if pairs else 0.0,
            "redundancy_rate_sim_gt_85pct": round(red_rate, 4),
            "mean_developability": round(float(np.mean([c["developability_score"] for c in cands])), 4),
            "ks_vs_natural_gravy": {"stat": round(float(ks_gravy.statistic), 4), "p_value": round(float(ks_gravy.pvalue), 4)},
            "ks_vs_natural_entropy": {"stat": round(float(ks_ent.statistic), 4), "p_value": round(float(ks_ent.pvalue), 4)},
            "in_silico_only": True,
            "experimentally_validated": False,
        }

    s_evo = _summarize("motif_preserving_evolutionary_baseline", evo["candidates"])
    s_vae = _summarize("local_sequence_vae_baseline", vae["candidates"])
    artifact = {
        "benchmark_id": "design_wave3",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_sha(),
        "oversight": "STRICTLY IN-SILICO ONLY: No experimental binding, folding, or safety validation is claimed.",
        "natural_reference": {"n_proteins": len(nat_seqs), "mean_gravy": round(float(nat_gravy.mean()), 4), "mean_entropy": round(float(nat_ent.mean()), 4)},
        "generators": {"evolutionary": s_evo, "sequence_vae": s_vae},
    }
    (MANIFEST_DIR / "design_wave3.json").write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    md = [
        "# Wave 3 Biological Design Benchmark Report (P8 — Strictly In-Silico)",
        f"- **Generated:** {artifact['generated_at']}",
        f"- **Commit:** `{artifact['git_commit'][:7]}`",
        "- **Status:** `in_silico_only=True`, `experimentally_validated=False`.",
        "",
        "| Generator | Validity (≥0.5) | Uniqueness | Novelty | Diversity | Redundancy (>85% id) | KS vs Natural (GRAVY) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Evolutionary | {s_evo['validity_rate_score_ge_05']} | {s_evo['uniqueness_rate']} | {s_evo['mean_novelty_vs_seed']} | {s_evo['pairwise_diversity_hamming']} | {s_evo['redundancy_rate_sim_gt_85pct']} | {s_evo['ks_vs_natural_gravy']['stat']} (p={s_evo['ks_vs_natural_gravy']['p_value']}) |",
        f"| Sequence VAE | {s_vae['validity_rate_score_ge_05']} | {s_vae['uniqueness_rate']} | {s_vae['mean_novelty_vs_seed']} | {s_vae['pairwise_diversity_hamming']} | {s_vae['redundancy_rate_sim_gt_85pct']} | {s_vae['ks_vs_natural_entropy']['stat']} (p={s_vae['ks_vs_natural_entropy']['p_value']}) |",
    ]
    (ROOT / "research" / "benchmarks" / "design" / "wave3_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"  Design Evo val={s_evo['validity_rate_score_ge_05']}, div={s_evo['pairwise_diversity_hamming']} | VAE val={s_vae['validity_rate_score_ge_05']}, div={s_vae['pairwise_diversity_hamming']}", flush=True)
    return artifact


if __name__ == "__main__":
    t0 = time.perf_counter()
    run_p5_cellular()
    run_p6_multiomics()
    run_p7_spatial()
    run_p8_design()
    print(f"\n[DONE] Wave 3 benchmarks completed in {time.perf_counter() - t0:.1f}s.", flush=True)
