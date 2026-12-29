"""ASCLEPIA v4.1.0 — Deeper Science & Calibration Closure Suite (release_clean).

Covers:
1. Full-scale human RECON1 (3,741 rxns, 2,766 mets, 1,905 genes) sparse HiGHS LP FBA + KOs
2. Exact degree-sum-matched BioPlex 3.0 (293T & HCT116) hub-tertile audit + cross-assay ECE calibration
3. ClinVar 60-gene missense coordinate coverage breakdown (explaining 817 vs 2,602)
4. 5-state hepatic+beta OGTT ODE Leave-One-Point-Out (LOO) CV + finite-difference sensitivity matrix
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.sparse import csc_matrix
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.experiment.schema import capture_git_provenance
from engines.cellular_engine.metabolism import evaluate_gpr
from engines.organism_engine.physiology import simulate_ogtt_five_state_hepatic
from engines.protein_engine.assay_aware import AssayAwarePPICalibrator
from engines.protein_engine.calibrated_ppi import CalibratedPPIPredictor
from engines.protein_engine.ppi import compute_link_metrics

RAW = ROOT / "data" / "raw" / "real_world"
EMB = ROOT / "data" / "embeddings"
MANIFEST_DIR = ROOT / "research" / "results" / "manifests"
REPORT_DIR = ROOT / "research" / "benchmarks" / "v41"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------------------
# 1. Full Human RECON1 Sparse HiGHS LP FBA & Central-Carbon Gene Knockouts
# ------------------------------------------------------------------------------
def run_recon1_human_fba() -> dict[str, Any]:
    print("\n=== [1] Full Human RECON1 Sparse LP FBA & Central-Carbon Knockouts ===", flush=True)
    t0 = time.perf_counter()
    rd = json.loads((RAW / "bigg_RECON1.json").read_text(encoding="utf-8"))
    mets = {m["id"]: i for i, m in enumerate(rd["metabolites"])}
    rxns = rd["reactions"]
    n_m, n_r = len(mets), len(rxns)

    rows, cols, vals = [], [], []
    obj = np.zeros(n_r, dtype=np.float64)
    base_bounds = []
    for j, r in enumerate(rxns):
        for mk, cv in r["metabolites"].items():
            if mk in mets:
                rows.append(mets[mk]); cols.append(j); vals.append(float(cv))
        obj[j] = -float(r.get("objective_coefficient", 0.0))
        base_bounds.append((float(r["lower_bound"]), float(r["upper_bound"])))
    S = csc_matrix((vals, (rows, cols)), shape=(n_m, n_r), dtype=np.float64)
    beq = np.zeros(n_m, dtype=np.float64)

    def _solve(bounds: list[tuple[float, float]]) -> tuple[str, float, float]:
        res = linprog(obj, A_eq=S, b_eq=beq, bounds=bounds, method="highs")
        if not res.success:
            return "infeasible", 0.0, 0.0
        resid = float(np.max(np.abs(S @ res.x)))
        return "optimal", float(-obj @ res.x), resid

    wt_status, wt_val, wt_resid = _solve(base_bounds)
    print(f"  RECON1 WT: status={wt_status}, obj={wt_val:.5f}, max_resid={wt_resid:.2e}", flush=True)

    sym_to_ids: dict[str, list[str]] = {}
    for g in rd["genes"]:
        nm = str(g.get("name", "")).upper().strip()
        if nm:
            sym_to_ids.setdefault(nm, []).append(str(g["id"]).upper())

    probe_genes = ["HK1", "HK2", "G6PD", "PKM", "PKM2", "LDHA", "PFKM", "CS", "IDH1", "PDHA1", "GLS", "SDHA", "GAPDH", "PGK1", "GPI", "ENO1", "TPI1"]
    ko_results = {}
    for sym in probe_genes:
        gids = set(sym_to_ids.get(sym, []))
        if not gids:
            continue
        b_ko = list(base_bounds)
        n_blocked = 0
        for j, r in enumerate(rxns):
            gpr = str(r.get("gene_reaction_rule", "")).strip()
            if not gpr:
                continue
            # Fast substring guard before AST parse
            if any(gid in gpr.upper() for gid in gids):
                try:
                    if not evaluate_gpr(gpr, gids):
                        b_ko[j] = (0.0, 0.0)
                        n_blocked += 1
                except Exception:
                    continue
        st, val, _ = _solve(b_ko)
        ratio = round(val / max(wt_val, 1e-9), 4) if wt_val > 1e-9 else 0.0
        ko_results[sym] = {"n_bigg_gene_ids": len(gids), "n_rxns_blocked": n_blocked, "status": st, "rel_biomass": ratio}
    print(f"  Evaluated {len(ko_results)} classic human central-carbon genes in {time.perf_counter()-t0:.1f}s", flush=True)
    return {
        "model_id": "bigg_RECON1",
        "n_reactions": n_r,
        "n_metabolites": n_m,
        "n_genes": len(rd["genes"]),
        "objective_reaction": [r["id"] for r in rxns if r.get("objective_coefficient", 0) != 0],
        "wt_status": wt_status,
        "wt_objective_value": round(wt_val, 5),
        "wt_max_mass_balance_residual": float(f"{wt_resid:.2e}"),
        "knockouts": ko_results,
        "runtime_seconds": round(time.perf_counter() - t0, 1),
    }


# ------------------------------------------------------------------------------
# 2. Exact Degree-Sum-Matched BioPlex 3.0 Hub-Tertiles & Cross-Assay Calibration
# ------------------------------------------------------------------------------
def run_bioplex_exact_degree_and_calibration() -> dict[str, Any]:
    print("\n=== [2] BioPlex 3.0 Exact Degree-Matched Hub-Tertiles & Assay-Aware Calibration ===", flush=True)
    pred = CalibratedPPIPredictor()
    assert pred._ensure_embeddings() and pred._ensure_head() and pred._model is not None
    assert pred._embs is not None and pred._id_to_idx is not None
    id2i = pred._id_to_idx
    embs = pred._embs
    import torch

    def _logits(pairs: np.ndarray) -> np.ndarray:
        out = np.empty(len(pairs), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(pairs), 16384):
                sl = pairs[i : i + 16384]
                u_arr = np.asarray(embs[sl[:, 0]], dtype=np.float32)
                v_arr = np.asarray(embs[sl[:, 1]], dtype=np.float32)
                # Build compact batch index tensor
                xb = torch.tensor(np.vstack([u_arr, v_arr]), dtype=torch.float32)
                nb = len(sl)
                eb = torch.tensor([list(range(nb)), list(range(nb, 2 * nb))], dtype=torch.long)
                out[i : i + nb] = pred._model(xb, eb).cpu().numpy()
        return out

    def _load_bp(fname: str) -> tuple[np.ndarray, set[tuple[int, int]], np.ndarray]:
        raw_bp = json.loads((RAW / fname).read_text(encoding="utf-8"))
        es = []
        for e in raw_bp.get("edges", []):
            a, b = id2i.get(e["source_uniprot"].upper()), id2i.get(e["target_uniprot"].upper())
            if a is not None and b is not None and a != b:
                es.append((min(a, b), max(a, b)))
        es = sorted(set(es))
        deg = np.zeros(len(id2i), dtype=np.int32)
        for a, b in es:
            deg[a] += 1; deg[b] += 1
        return np.asarray(es, dtype=np.int64), set(es), deg

    def _exact_deg_negs(pos: np.ndarray, pool: np.ndarray, deg: np.ndarray, forb: set[tuple[int, int]], seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        # Group pool nodes by exact degree (or closest degree lookup)
        by_deg: dict[int, np.ndarray] = {}
        order = np.argsort(deg[pool])
        sp = pool[order]; sd = deg[sp]
        uniq_d, starts = np.unique(sd, return_index=True)
        for k, dval in enumerate(uniq_d):
            en = starts[k + 1] if k + 1 < len(starts) else len(sp)
            by_deg[int(dval)] = sp[starts[k]:en]

        def _pick_deg(target_d: int) -> int:
            arr = by_deg.get(target_d)
            if arr is not None and len(arr) > 0:
                return int(arr[rng.integers(len(arr))])
            idx_c = int(np.clip(np.searchsorted(uniq_d, target_d), 0, len(uniq_d) - 1))
            arr = by_deg[int(uniq_d[idx_c])]
            return int(arr[rng.integers(len(arr))])

        negs = np.empty_like(pos)
        for i, (u, v) in enumerate(pos):
            du, dv = int(deg[u]), int(deg[v])
            a, b = _pick_deg(du), _pick_deg(dv)
            tries = 0
            while (a == b or (min(a, b), max(a, b)) in forb) and tries < 20:
                a, b = _pick_deg(du), _pick_deg(dv)
                tries += 1
            negs[i] = (min(a, b), max(a, b))
        return negs

    # Sample up to 20k per cell line for crisp exact degree matching + speed
    rng_s = np.random.default_rng(42)
    results = {}
    cached_splits = {}
    for name, fn in (("bioplex_293t", "bioplex3_external_ppi.json"), ("bioplex_hct116", "bioplex3_hct116_external_ppi.json")):
        bp_all, bp_set, deg = _load_bp(fn)
        idx_s = sorted(rng_s.choice(len(bp_all), size=min(20000, len(bp_all)), replace=False).tolist())
        pos = bp_all[idx_s]
        pool = np.asarray(sorted({int(z) for pr in bp_all for z in pr}), dtype=np.int64)
        neg = _exact_deg_negs(pos, pool, deg, bp_set, seed=42)
        p_sum = deg[pos[:, 0]] + deg[pos[:, 1]]
        n_sum = deg[neg[:, 0]] + deg[neg[:, 1]]
        ee = np.vstack([pos, neg])
        yy = np.asarray([1] * len(pos) + [0] * len(neg), dtype=np.int32)
        lg = _logits(ee)
        raw_p = 1.0 / (1.0 + np.exp(-np.clip(lg / max(pred._temperature, 1e-3), -20, 20)))
        overall = compute_link_metrics(yy, raw_p, seed=42, n_bootstrap=200)
        q1, q2 = np.quantile(p_sum, [0.33, 0.67])
        tertiles = {}
        for tname, msk_p in (("low_degree", p_sum <= q1), ("mid_degree", (p_sum > q1) & (p_sum <= q2)), ("high_degree", p_sum > q2)):
            full_msk = np.concatenate([msk_p, msk_p])
            tertiles[tname] = {"n_pos": int(msk_p.sum()), "roc_auc": round(float(roc_auc_score(yy[full_msk], raw_p[full_msk])), 4)}
        results[name] = {
            "n_pos_sampled": int(len(pos)),
            "pos_mean_pair_deg": round(float(p_sum.mean()), 2),
            "neg_mean_pair_deg": round(float(n_sum.mean()), 2),
            "degree_gap": round(abs(float(p_sum.mean() - n_sum.mean())), 2),
            "uncalibrated_string_head": overall,
            "tertiles": tertiles,
        }
        cached_splits[name] = (lg, yy, raw_p)
        print(f"  {name}: pos/neg deg={p_sum.mean():.1f}/{n_sum.mean():.1f} (gap={abs(p_sum.mean()-n_sum.mean()):.2f}) | ROC={overall['roc_auc']} | ECE={overall['ece']} | tertiles={tertiles}", flush=True)

    # Fit assay-aware calibrator on BioPlex 293T -> evaluate calibration on BioPlex HCT116!
    cal = AssayAwarePPICalibrator()
    params = cal.fit_assay("BioPlex_293T_APMS", cached_splits["bioplex_293t"][0], cached_splits["bioplex_293t"][1])
    lg_h, y_h, raw_h = cached_splits["bioplex_hct116"]
    cal_h = np.asarray([cal.predict_probability("BioPlex_293T_APMS", float(z))["probability"] for z in lg_h], dtype=np.float32)
    m_raw_h = compute_link_metrics(y_h, raw_h, seed=42, n_bootstrap=0)
    m_cal_h = compute_link_metrics(y_h, cal_h, seed=42, n_bootstrap=0)
    print(f"  Assay-aware cal (293T -> HCT116): ECE {m_raw_h['ece']} -> {m_cal_h['ece']} | Brier {m_raw_h['brier_score']} -> {m_cal_h['brier_score']}", flush=True)
    return {
        "checkpoint_verified_sha256": pred._resolved_sha,
        "exact_degree_matched_evaluations": results,
        "cross_assay_calibration_293t_to_hct116": {
            "calibrator_params": params,
            "hct116_raw_ece": m_raw_h["ece"],
            "hct116_calibrated_ece": m_cal_h["ece"],
            "hct116_raw_brier": m_raw_h["brier_score"],
            "hct116_calibrated_brier": m_cal_h["brier_score"],
            "hct116_roc_auc": m_cal_h["roc_auc"],
        },
    }


# ------------------------------------------------------------------------------
# 3. ClinVar Missense Coordinate Coverage Breakdown (Explaining 817 vs 2,602)
# ------------------------------------------------------------------------------
def run_clinvar_coordinate_audit() -> dict[str, Any]:
    print("\n=== [3] ClinVar 60-Gene Missense Coordinate Audit ===", flush=True)
    aa3 = {"Ala":"A","Arg":"R","Asn":"N","Asp":"D","Cys":"C","Gln":"Q","Glu":"E","Gly":"G","His":"H","Ile":"I","Leu":"L","Lys":"K","Met":"M","Phe":"F","Pro":"P","Ser":"S","Thr":"T","Trp":"W","Tyr":"Y","Val":"V"}
    pat = re.compile(r"\(p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)")
    rows = json.loads((RAW / "clinvar_grch38_large_balanced.json").read_text(encoding="utf-8"))
    u4 = json.loads((RAW / "uniprot_human_ppi4.json").read_text(encoding="utf-8"))["proteins"]
    g_to_seq = {p["gene_symbol"].upper(): p["sequence"] for p in u4 if p.get("gene_symbol")}

    counts: Counter[str] = Counter()
    matched_genes: set[str] = set()
    missing_genes: set[str] = set()
    mismatch_genes: set[str] = set()
    for r in rows:
        st = str(r.get("ReviewStatus", "")).lower()
        if "criteria provided" not in st or "no assertion" in st or "conflicting" in st:
            continue
        m = pat.search(str(r.get("Name", "")))
        if not m:
            continue
        a1, pos, a2 = aa3.get(m.group(1), ""), int(m.group(2)), aa3.get(m.group(3), "")
        if not a1 or not a2 or a1 == a2:
            continue
        gene = str(r["GeneSymbol"]).upper()
        seq = g_to_seq.get(gene)
        if not seq:
            counts["gene_missing_in_uniprot_ppi4"] += 1
            missing_genes.add(gene)
        elif pos < 1 or pos > len(seq):
            counts["pos_out_of_canonical_range"] += 1
            mismatch_genes.add(gene)
        elif seq[pos - 1] != a1:
            counts["wt_aa_mismatch_isoform_offset"] += 1
            mismatch_genes.add(gene)
        else:
            counts["exact_canonical_wt_match"] += 1
            matched_genes.add(gene)
    print(f"  Counts: {dict(counts)} | matched_genes={len(matched_genes)}, missing_genes={len(missing_genes)}, isoform_mismatch_genes={len(mismatch_genes)}", flush=True)
    return {
        "counts": dict(counts),
        "n_matched_genes": len(matched_genes),
        "n_missing_genes": len(missing_genes),
        "n_isoform_mismatch_genes": len(mismatch_genes),
        "sample_missing_genes": sorted(missing_genes)[:10],
        "sample_isoform_mismatch_genes": sorted(mismatch_genes)[:10],
    }


# ------------------------------------------------------------------------------
# 4. 5-State Hepatic+Beta OGTT ODE LOO CV & Local Sensitivity Matrix
# ------------------------------------------------------------------------------
def run_ogtt_loo_and_sensitivity() -> dict[str, Any]:
    print("\n=== [4] 5-State Hepatic+Beta OGTT ODE LOO CV & Sensitivity ===", flush=True)
    t_obs = np.array([0.0, 30.0, 60.0, 90.0, 120.0, 180.0])
    regimes = {
        "healthy": (np.array([90.0, 145.0, 132.0, 108.0, 96.0, 88.0]), 90.0),
        "igt": (np.array([102.0, 178.0, 192.0, 172.0, 156.0, 128.0]), 102.0),
        "t2d": (np.array([138.0, 224.0, 258.0, 248.0, 226.0, 188.0]), 138.0),
    }
    loo_rmse = {}
    for rname, (y, g0) in regimes.items():
        errs = []
        for hold in range(1, len(t_obs)):  # hold out each post-fasting timepoint!
            tr = [i for i in range(len(t_obs)) if i != hold]
            def _l(p):
                d, b, e = p
                if d < 40 or b < 0.05 or b > 1.5 or e < -0.5 or e > 5.0:
                    return 1e9
                s = simulate_ogtt_five_state_hepatic(oral_glucose_dose_mg_dl=float(d), fasting_glucose_mg_dl=float(g0), beta_cell_function=float(b), hepatic_egp_excess=float(e))
                return float(np.mean((np.interp(t_obs[tr], s["time_min"], s["glucose_mg_dl"]) - y[tr]) ** 2))
            d, b, e = minimize(_l, [130.0, 0.7, 0.5], method="Nelder-Mead", options={"maxiter": 100}).x
            s = simulate_ogtt_five_state_hepatic(oral_glucose_dose_mg_dl=float(d), fasting_glucose_mg_dl=float(g0), beta_cell_function=float(b), hepatic_egp_excess=float(e))
            pred_v = float(np.interp(t_obs[hold], s["time_min"], s["glucose_mg_dl"]))
            errs.append((pred_v - float(y[hold])) ** 2)
        loo_rmse[rname] = round(float(np.sqrt(np.mean(errs))), 2)

    # Local sensitivity of peak & 2h glucose to +10% perturbation around healthy baseline
    base_p = {"oral_glucose_dose_mg_dl": 120.0, "k_abs_min": 0.035, "beta_cell_function": 1.0, "hepatic_egp_excess": 0.5, "p1_gb_effectiveness": 0.025}
    b0 = simulate_ogtt_five_state_hepatic(**base_p)["summary"]
    sens = {}
    for k, v in base_p.items():
        p1 = dict(base_p); p1[k] = v * 1.1
        b1 = simulate_ogtt_five_state_hepatic(**p1)["summary"]
        sens[k] = {
            "delta_peak_mg_dl_per_10pct": round(b1["peak_glucose_mg_dl"] - b0["peak_glucose_mg_dl"], 2),
            "delta_2h_mg_dl_per_10pct": round(b1["two_hour_glucose_mg_dl"] - b0["two_hour_glucose_mg_dl"], 2),
        }
    print(f"  5-state LOO CV RMSE (mg/dL): {loo_rmse}", flush=True)
    return {"loo_cv_rmse_mg_dl": loo_rmse, "local_sensitivity_plus10pct": sens, "clinical_use_permitted": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    prov = capture_git_provenance(ROOT, script_path=__file__, require_clean=not args.allow_dirty)
    t0 = time.perf_counter()

    recon = run_recon1_human_fba()
    bp = run_bioplex_exact_degree_and_calibration()
    cv = run_clinvar_coordinate_audit()
    ogtt = run_ogtt_loo_and_sensitivity()

    art = {
        "benchmark_id": "v41_deep_science_suite",
        "provenance": prov,
        "in_silico_only": True,
        "experimentally_validated": False,
        "clinical_use_permitted": False,
        "recon1_human_fba": recon,
        "bioplex_exact_deg_and_assay_calibration": bp,
        "clinvar_coordinate_audit": cv,
        "ogtt_5state_loo_and_sensitivity": ogtt,
        "runtime_seconds": round(time.perf_counter() - t0, 1),
    }
    (MANIFEST_DIR / "v41_deep_science_suite.json").write_text(json.dumps(art, indent=2), encoding="utf-8")

    md = [
        "# ASCLEPIA `v4.1.0` Deeper Science Closure Report (Auto-Generated)",
        f"- **Git Commit:** `{prov['git_commit']}` (`git_dirty={prov['git_dirty']}`, `run_grade={prov['run_grade']}`)",
        "",
        "## 1. Full Human `RECON1` Sparse HiGHS LP FBA",
        f"- **Size:** `{recon['n_reactions']}` reactions, `{recon['n_metabolites']}` metabolites, `{recon['n_genes']}` genes",
        f"- **WT:** `status={recon['wt_status']}`, `obj={recon['wt_objective_value']}`, `max_residual={recon['wt_max_mass_balance_residual']}`",
        f"- **Central-carbon KOs evaluated:** `{len(recon['knockouts'])}` genes",
        "",
        "## 2. Exact Degree-Matched `BioPlex 3.0` Hub-Tertiles & Assay-Aware Calibration",
        f"- **`293T → HCT116` Assay-Aware Calibration:** ECE **`{bp['cross_assay_calibration_293t_to_hct116']['hct116_raw_ece']} → {bp['cross_assay_calibration_293t_to_hct116']['hct116_calibrated_ece']}`** | Brier **`{bp['cross_assay_calibration_293t_to_hct116']['hct116_raw_brier']} → {bp['cross_assay_calibration_293t_to_hct116']['hct116_calibrated_brier']}`**",
        f"- **293T degree gap:** `{bp['exact_degree_matched_evaluations']['bioplex_293t']['degree_gap']}` | **HCT116 degree gap:** `{bp['exact_degree_matched_evaluations']['bioplex_hct116']['degree_gap']}`",
        "",
        "## 3. ClinVar 60-Gene Missense Coordinate Coverage Breakdown",
        f"- `{cv['counts']}` (matched genes=`{cv['n_matched_genes']}`, missing=`{cv['n_missing_genes']}`, isoform mismatch=`{cv['n_isoform_mismatch_genes']}`)",
        "",
        "## 4. 5-State Hepatic+Beta OGTT ODE LOO CV & Sensitivity",
        f"- **LOO CV RMSE (mg/dL):** `{ogtt['loo_cv_rmse_mg_dl']}` (`clinical_use_permitted=False`)",
    ]
    (REPORT_DIR / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[DONE] v4.1.0 deep science suite finished cleanly in {art['runtime_seconds']}s (git_dirty={prov['git_dirty']}).", flush=True)


if __name__ == "__main__":
    main()
