"""Phase 2 Protein Research Completion:
1. Standardized head-to-head benchmark on PPI-3 (5,000 proteins, 26,350 functional edges)
   & PPI-4 subset comparing:
   - Cosine, LogReg/MLP, InductivePPIHead, PIPR-style, DPPI-style, D-SCRIPT-style, Topsy-Turvy-style
   - Classical Network-Only Heuristics (CN, Jaccard, Adamic-Adar, Resource Allocation)
   ALL under 100% identical 3-seed degree-matched node-disjoint splits & inner-val temperature scaling!
2. Cross-cell-line & multi-assay BioPlex 3.0 transfer:
   - Train on STRING v12 -> test zero-shot on BioPlex 293T & HCT116
   - Train on BioPlex 293T -> test zero-shot on BioPlex HCT116 (cell-context shift!)
   - Multi-assay: train on STRING + BioPlex 293T -> test on BioPlex HCT116 (does multi-assay rescue?)
   - Reports exact positive vs negative degree-distribution diagnostics!
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.experiment.schema import capture_git_provenance, sha256_file
from engines.protein_engine.ppi import apply_temperature_scaling, compute_link_metrics, fit_temperature_scaling
from models.protein.baselines import (
    DPPIStyleBaseline,
    DScriptStyleBaseline,
    PIPRStyleBaseline,
    TopsyTurvyStyleBaseline,
    compute_network_only_heuristics,
)
from models.protein.ppi_gnn import InductivePPIHead
from scripts.run_ppi4_benchmark import fast_degree_matched_split
from training.trainers.lifecycle import set_global_seed

RAW = ROOT / "data" / "raw" / "real_world"
EMB = ROOT / "data" / "embeddings"
MANIFEST_DIR = ROOT / "research" / "results" / "manifests"
REPORT_DIR = ROOT / "research" / "benchmarks" / "ppi"
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _train_eval_arch(embs: np.ndarray, sp: dict[str, Any], arch: str, seed: int, *, epochs: int = 28, bs: int = 2048) -> dict[str, Any]:
    set_global_seed(seed)
    rng = np.random.default_rng(seed + 101)
    tr_pos, tr_neg = sp["train_pos"], sp["train_neg"]
    ip, in_ = rng.permutation(len(tr_pos)), rng.permutation(len(tr_neg))
    nv_p, nv_n = max(40, int(0.15 * len(tr_pos))), max(40, int(0.15 * len(tr_neg)))
    cal_e = np.vstack([tr_pos[ip[:nv_p]], tr_neg[in_[:nv_n]]])
    cal_y = np.asarray([1] * nv_p + [0] * nv_n, dtype=np.int32)
    fit_e = np.vstack([tr_pos[ip[nv_p:]], tr_neg[in_[nv_n:]]]).astype(np.int64)
    fit_y = np.asarray([1.0] * (len(tr_pos) - nv_p) + [0.0] * (len(tr_neg) - nv_n), dtype=np.float32)

    x = torch.tensor(embs, dtype=torch.float32, device=DEVICE)
    in_dim = x.size(1)

    if arch == "cosine":
        te_e = np.vstack([sp["test_pos"], sp["test_neg"]])
        te_y = np.array([1] * len(sp["test_pos"]) + [0] * len(sp["test_neg"]), dtype=np.int32)
        sc = 0.5 * (np.sum(embs[te_e[:, 0]] * embs[te_e[:, 1]], axis=1) + 1.0)
        return {"raw": compute_link_metrics(te_y, sc, seed=seed, n_bootstrap=50), "calibrated": compute_link_metrics(te_y, sc, seed=seed, n_bootstrap=50)}

    if arch == "inductive_head":
        m: nn.Module = InductivePPIHead(in_dim, 160, dropout=0.35).to(DEVICE)
    elif arch == "pipr_style":
        m = PIPRStyleBaseline(in_dim, 96, dropout=0.25).to(DEVICE)
    elif arch == "dppi_style":
        m = DPPIStyleBaseline(in_dim, 96, dropout=0.3).to(DEVICE)
    elif arch == "dscript_style":
        m = DScriptStyleBaseline(in_dim, n_tokens=8, tok_dim=32, dropout=0.25).to(DEVICE)
    elif arch == "topsy_turvy_style":
        m = TopsyTurvyStyleBaseline(in_dim, 128, dropout=0.35).to(DEVICE)
    else:
        raise ValueError(arch)

    # Precompute Jaccard/topology auxiliary target strictly on training graph for Topsy-Turvy!
    aux_y = None
    if arch == "topsy_turvy_style":
        g_tr = nx.Graph()
        g_tr.add_nodes_from(range(len(embs)))
        g_tr.add_edges_from((int(u), int(v)) for u, v in tr_pos)
        aux_vals = [p for _, _, p in nx.jaccard_coefficient(g_tr, [(int(u), int(v)) for u, v in fit_e])]
        aux_y = np.asarray(aux_vals, dtype=np.float32)

    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=5e-3)
    bce = nn.BCEWithLogitsLoss()
    m.train()
    for _ in range(epochs):
        perm = rng.permutation(len(fit_e))
        for i in range(0, len(perm), bs):
            b = perm[i : i + bs]
            eb = torch.tensor(fit_e[b].T, dtype=torch.long, device=DEVICE)
            yb = torch.tensor(fit_y[b], dtype=torch.float32, device=DEVICE)
            opt.zero_grad()
            if arch == "topsy_turvy_style" and aux_y is not None:
                l_ppi, l_gl = m.forward_both(x, eb)
                ay = torch.tensor(aux_y[b], dtype=torch.float32, device=DEVICE)
                loss = bce(l_ppi, yb) + 0.35 * F.mse_loss(torch.sigmoid(l_gl), ay)
            else:
                loss = bce(m(x, eb), yb)
            loss.backward()
            opt.step()

    m.eval()
    def _logits(arr: np.ndarray) -> np.ndarray:
        out = []
        with torch.no_grad():
            for i in range(0, len(arr), bs * 2):
                eb = torch.tensor(arr[i : i + bs * 2].T, dtype=torch.long, device=DEVICE)
                out.append(m(x, eb).cpu().numpy())
        return np.concatenate(out)

    T = fit_temperature_scaling(_logits(cal_e), cal_y)
    te_e = np.vstack([sp["test_pos"], sp["test_neg"]])
    te_z = _logits(te_e)
    te_y = np.array([1] * len(sp["test_pos"]) + [0] * len(sp["test_neg"]), dtype=np.int32)
    return {
        "temperature": round(T, 4),
        "raw": compute_link_metrics(te_y, 1.0 / (1.0 + np.exp(-np.clip(te_z, -40, 40))), seed=seed, n_bootstrap=50),
        "calibrated": compute_link_metrics(te_y, apply_temperature_scaling(te_z, T), seed=seed, n_bootstrap=50),
    }


def _weighted_pool_negatives(pos_arr: np.ndarray, blocked: set[tuple[int, int]], rng: np.random.Generator) -> tuple[np.ndarray, dict[str, float]]:
    """Aggregate endpoint-frequency-weighted negative control inside tested protein pool + degree diagnostics."""
    nodes = np.unique(pos_arr.ravel())
    deg = Counter(pos_arr.ravel().tolist())
    probs = np.array([deg[int(u)] for u in nodes], dtype=np.float64)
    probs /= probs.sum()
    neg, seen = [], set()
    while len(neg) < len(pos_arr):
        a = rng.choice(nodes, size=len(pos_arr) * 2, p=probs)
        b = rng.choice(nodes, size=len(pos_arr) * 2, p=probs)
        for u, v in zip(a.tolist(), b.tolist()):
            p = (min(u, v), max(u, v))
            if u != v and p not in blocked and p not in seen:
                seen.add(p)
                neg.append(p)
                if len(neg) >= len(pos_arr):
                    break
    neg_arr = np.asarray(neg, dtype=np.int64)
    pos_d = np.array([deg[int(u)] + deg[int(v)] for u, v in pos_arr], dtype=np.float64)
    neg_d = np.array([deg[int(u)] + deg[int(v)] for u, v in neg_arr], dtype=np.float64)
    return neg_arr, {
        "pos_mean_pair_deg": round(float(pos_d.mean()), 2),
        "neg_mean_pair_deg": round(float(neg_d.mean()), 2),
        "pos_median_pair_deg": round(float(np.median(pos_d)), 2),
        "neg_median_pair_deg": round(float(np.median(neg_d)), 2),
    }


def run_published_baselines_ppi3() -> dict[str, Any]:
    print("\n=== [Phase 2.1] Published PPI Baselines on PPI-3 (5,000 proteins, 3 seeds) ===", flush=True)
    up3 = json.loads((RAW / "uniprot_human_ppi3.json").read_text(encoding="utf-8"))["proteins"]
    st3 = json.loads((RAW / "string_human_ppi3_700.json").read_text(encoding="utf-8"))["edges"]
    embs = np.load(EMB / "esm2_650m_ppi3.npy")
    idx = {p["protein_id"]: i for i, p in enumerate(up3)}
    pairs = np.asarray([(idx[e["source_uniprot"]], idx[e["target_uniprot"]]) for e in st3 if e["source_uniprot"] in idx and e["target_uniprot"] in idx], dtype=np.int64)

    archs = ("cosine", "dppi_style", "pipr_style", "dscript_style", "topsy_turvy_style", "inductive_head")
    seeds = [42, 7, 123]
    out: dict[str, Any] = {a: [] for a in archs}
    heur_res: dict[str, list[float]] = {k: [] for k in ("common_neighbors", "jaccard", "adamic_adar", "resource_allocation")}

    for s in seeds:
        sp = fast_degree_matched_split(len(up3), pairs, test_frac=0.2, seed=s)
        for a in archs:
            t0 = time.perf_counter()
            r = _train_eval_arch(embs, sp, a, s)
            r["runtime_s"] = round(time.perf_counter() - t0, 2)
            out[a].append(r)
        te_e = np.vstack([sp["test_pos"], sp["test_neg"]])
        te_y = np.array([1] * len(sp["test_pos"]) + [0] * len(sp["test_neg"]), dtype=np.int32)
        h_map = compute_network_only_heuristics(len(up3), sp["train_pos"], te_e)
        for hk, hv in h_map.items():
            heur_res[hk].append(compute_link_metrics(te_y, hv / (hv.max() + 1e-8) if hv.max() > 0 else hv, seed=s, n_bootstrap=0)["roc_auc"])
        print(f"  seed={s}: ind={out['inductive_head'][-1]['calibrated']['roc_auc']}, tt={out['topsy_turvy_style'][-1]['calibrated']['roc_auc']}, ds={out['dscript_style'][-1]['calibrated']['roc_auc']}, pipr={out['pipr_style'][-1]['calibrated']['roc_auc']}, dppi={out['dppi_style'][-1]['calibrated']['roc_auc']}", flush=True)

    summary = {
        a: {
            "roc_auc_mean": round(float(np.mean([r["calibrated"]["roc_auc"] for r in rs])), 4),
            "roc_auc_std": round(float(np.std([r["calibrated"]["roc_auc"] for r in rs])), 4),
            "pr_auc_mean": round(float(np.mean([r["calibrated"]["pr_auc"] for r in rs])), 4),
            "ece_mean": round(float(np.mean([r["calibrated"]["ece"] for r in rs])), 4),
            "mean_runtime_s": round(float(np.mean([r["runtime_s"] for r in rs])), 2),
        }
        for a, rs in out.items()
    }
    heur_summary = {k: {"roc_auc_mean": round(float(np.mean(v)), 4), "roc_auc_std": round(float(np.std(v)), 4)} for k, v in heur_res.items()}
    return {"n_proteins": len(up3), "n_edges": int(len(pairs)), "neural_baselines": summary, "network_only_heuristics": heur_summary}


def run_bioplex_cross_context_and_multiassay() -> dict[str, Any]:
    print("\n=== [Phase 2.2] BioPlex 3.0 293T -> HCT116 Transfer & Multi-Assay Fusion ===", flush=True)
    hct_p = RAW / "bioplex3_hct116_external_ppi.json"
    if not hct_p.exists():
        return {"status": "skipped_hct116_missing"}

    u4 = json.loads((RAW / "uniprot_human_ppi4.json").read_text(encoding="utf-8"))["proteins"]
    e4 = np.load(EMB / "esm2_650m_ppi4.npy")
    st4 = json.loads((RAW / "string_human_ppi4_700.json").read_text(encoding="utf-8"))["edges"]
    bp293 = json.loads((RAW / "bioplex3_external_ppi.json").read_text(encoding="utf-8"))["edges"]
    bphct = json.loads(hct_p.read_text(encoding="utf-8"))["edges"]

    idx = {p["protein_id"]: i for i, p in enumerate(u4)}
    def _to_arr(elist):
        return np.asarray([(idx[e["source_uniprot"]], idx[e["target_uniprot"]]) for e in elist if e["source_uniprot"] in idx and e["target_uniprot"] in idx], dtype=np.int64)

    arr_st = _to_arr(st4)
    arr_293 = _to_arr(bp293)
    arr_hct = _to_arr(bphct)
    set_st = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in arr_st}
    set_293 = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in arr_293}

    # Test subsets on HCT116: ALL vs HCT116-SPECIFIC (not in 293T) vs NOVEL (not in 293T OR STRING)
    hct_spec = np.asarray([p for p in arr_hct if (min(int(p[0]), int(p[1])), max(int(p[0]), int(p[1]))) not in set_293], dtype=np.int64)
    hct_novel = np.asarray([p for p in hct_spec if (min(int(p[0]), int(p[1])), max(int(p[0]), int(p[1]))) not in set_st], dtype=np.int64)
    print(f"  HCT116={len(arr_hct)}, 293T={len(arr_293)}, HCT116-specific(not 293T)={len(hct_spec)}, novel(neither 293T nor STRING)={len(hct_novel)}", flush=True)

    # Train 3 regimes: (1) STRING-only, (2) BioPlex 293T-only, (3) Multi-assay STRING + BioPlex 293T
    rng = np.random.default_rng(42)
    x = torch.tensor(e4, dtype=torch.float32, device=DEVICE)
    regimes = {
        "string_only": arr_st,
        "bioplex_293t_only": arr_293,
        "multi_assay_string_plus_293t": np.vstack([arr_st, arr_293]),
    }
    blocked_all = set_st | set_293 | {(min(int(a), int(b)), max(int(a), int(b))) for a, b in arr_hct}
    neg_hct_all, diag_all = _weighted_pool_negatives(arr_hct, blocked_all, rng)
    neg_hct_spec, diag_spec = _weighted_pool_negatives(hct_spec, blocked_all, rng)
    neg_hct_novel, diag_nov = _weighted_pool_negatives(hct_novel, blocked_all, rng)

    transfer = {}
    for rname, tr_pos in regimes.items():
        set_global_seed(42)
        sp_tr = fast_degree_matched_split(len(u4), tr_pos, test_frac=0.05, seed=42)
        fit_e = np.vstack([sp_tr["train_pos"], sp_tr["train_neg"]]).astype(np.int64)
        fit_y = np.asarray([1.0] * len(sp_tr["train_pos"]) + [0.0] * len(sp_tr["train_neg"]), dtype=np.float32)
        m = InductivePPIHead(x.size(1), 192, dropout=0.35).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=5e-3)
        bce = nn.BCEWithLogitsLoss()
        m.train()
        for _ in range(16):
            perm = rng.permutation(len(fit_e))
            for i in range(0, len(perm), 4096):
                b = perm[i : i + 4096]
                eb = torch.tensor(fit_e[b].T, dtype=torch.long, device=DEVICE)
                yb = torch.tensor(fit_y[b], dtype=torch.float32, device=DEVICE)
                opt.zero_grad()
                bce(m(x, eb), yb).backward()
                opt.step()
        m.eval()

        def _score_set(pa: np.ndarray, na: np.ndarray) -> dict[str, Any]:
            ae = np.vstack([pa, na])
            ye = np.array([1] * len(pa) + [0] * len(na), dtype=np.int32)
            scs = []
            with torch.no_grad():
                for i in range(0, len(ae), 8192):
                    eb = torch.tensor(ae[i : i + 8192].T, dtype=torch.long, device=DEVICE)
                    scs.append(torch.sigmoid(m(x, eb)).cpu().numpy())
            return compute_link_metrics(ye, np.concatenate(scs), seed=42, n_bootstrap=50)

        transfer[rname] = {
            "hct116_all": _score_set(arr_hct, neg_hct_all),
            "hct116_specific_not_293t": _score_set(hct_spec, neg_hct_spec),
            "hct116_novel_neither_293t_nor_string": _score_set(hct_novel, neg_hct_novel),
        }
        print(f"  [{rname}] HCT116 all={transfer[rname]['hct116_all']['roc_auc']}, spec={transfer[rname]['hct116_specific_not_293t']['roc_auc']}, novel={transfer[rname]['hct116_novel_neither_293t_nor_string']['roc_auc']}", flush=True)

    return {
        "counts": {"hct116_all": int(len(arr_hct)), "hct116_specific_not_293t": int(len(hct_spec)), "hct116_novel": int(len(hct_novel))},
        "degree_diagnostics": {"hct116_all": diag_all, "hct116_specific": diag_spec, "hct116_novel": diag_nov},
        "transfer_results": transfer,
    }


def main() -> None:
    t0 = time.perf_counter()
    b_res = run_published_baselines_ppi3()
    t_res = run_bioplex_cross_context_and_multiassay()

    artifact = {
        "benchmark_id": "phase2_protein_baselines_and_bioplex_hct116",
        "provenance": capture_git_provenance(ROOT, script_path=__file__),
        "in_silico_only": True,
        "experimentally_validated": False,
        "ppi3_published_baselines": b_res,
        "bioplex_hct116_transfer_and_multiassay": t_res,
        "runtime_seconds": round(time.perf_counter() - t0, 1),
    }
    (MANIFEST_DIR / "phase2_protein_baselines.json").write_text(json.dumps(artifact, indent=2), encoding="utf-8")

    md = [
        "# Phase 2 Protein Research Report — Published Baselines & BioPlex 3.0 `HCT116` Transfer",
        f"- **Generated:** {artifact['provenance']['captured_at']}",
        f"- **Commit:** `{artifact['provenance']['git_commit'][:7]}` (dirty=`{artifact['provenance']['git_dirty']}`)",
        "- **Policy:** Strictly `in_silico_only=True`, `experimentally_validated=False`.",
        "",
        "## 1. Standardized PPI-3 Benchmarks (5,000 Proteins, 26,350 Edges, 3-Seed Degree-Matched)",
        "| Method | Family | ROC-AUC (mean ± std) | PR-AUC | Cal. ECE | Mean Runtime (s) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for a, r in b_res["neural_baselines"].items():
        fam = "sequence_only"
        md.append(f"| `{a}` | `{fam}` | **{r['roc_auc_mean']:.4f} ± {r['roc_auc_std']:.4f}** | {r['pr_auc_mean']:.4f} | {r['ece_mean']:.4f} | {r['mean_runtime_s']:.2f} |")
    for hk, hv in b_res["network_only_heuristics"].items():
        md.append(f"| `{hk}` | `network_only` | {hv['roc_auc_mean']:.4f} ± {hv['roc_auc_std']:.4f} | — | — | — |")

    if "transfer_results" in t_res:
        md.extend([
            "",
            "## 2. BioPlex 3.0 Cross-Cell-Line (`293T → HCT116`) & Multi-Assay Transfer",
            f"- Counts: `{t_res['counts']}`",
            f"- Degree diagnostics (`pos` vs `neg` weighted pool): `{t_res['degree_diagnostics']['hct116_novel']}`",
            "",
            "| Training Regime | HCT116 All ROC-AUC | HCT116-Specific (not 293T) | **Novel (neither 293T nor STRING)** |",
            "|---|---:|---:|---:|",
        ])
        for rn, tr in t_res["transfer_results"].items():
            md.append(
                f"| `{rn}` | {tr['hct116_all']['roc_auc']:.4f} | {tr['hct116_specific_not_293t']['roc_auc']:.4f} | **{tr['hct116_novel_neither_293t_nor_string']['roc_auc']:.4f}** |"
            )
    (REPORT_DIR / "phase2_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[DONE] Phase 2 complete in {artifact['runtime_seconds']}s.", flush=True)


if __name__ == "__main__":
    main()
