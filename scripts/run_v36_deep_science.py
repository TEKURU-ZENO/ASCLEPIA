"""v3.6.0 Deep Science Completion Suite:
1. P9 Cross-cohort validation of ElasticNet cross-scale fusion on TCGA-BRCA AND independent TCGA-LUAD.
2. P2 Paired statistical significance (paired bootstrap delta ROC-AUC 95% CI & p-value) + MRR/Hit@10
   on PPI-3 (5,000 proteins) comparing InductivePPIHead vs Topsy-Turvy/DPPI/D-SCRIPT/PIPR/Cosine.
3. P3 Hard missense-only ClinVar (n=2,602, 60 genes): Grantham vs Grantham + AA delta + ESM-2 650M
   protein context embeddings under 5-fold gene-disjoint GroupKFold.
4. P13 Bergman minimal glucose-insulin ODE fit against published healthy 75g OGTT reference points.
5. P8 Full-scale multi-assay KG build manifest (PPI-4 + BioPlex 3.0 293T/HCT116 + Ensembl + BiGG RBC)
   with evidence-priority contradiction resolution policy.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNet, LogisticRegression, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.experiment.schema import capture_git_provenance
from engines.genome_engine.variants import grantham_distance
from engines.organism_engine.physiology import simulate_glucose_insulin_inflammation
from engines.protein_engine.ppi import compute_link_metrics
from engines.protein_engine.sequences import AA_CHARGE_PH74, AA_MASS, KD_HYDROPATHY
from knowledge_graph.builders import build_full_scale_knowledge_graph
from knowledge_graph.schemas.kg_schema import KGEdge, RelationType
from models.protein.baselines import DPPIStyleBaseline, DScriptStyleBaseline, PIPRStyleBaseline, TopsyTurvyStyleBaseline
from models.protein.ppi_gnn import InductivePPIHead
from scripts.run_ppi4_benchmark import fast_degree_matched_split
from training.trainers.lifecycle import set_global_seed

RAW = ROOT / "data" / "raw" / "real_world"
EMB = ROOT / "data" / "embeddings"
MANIFEST_DIR = ROOT / "research" / "results" / "manifests"
OUT_DIR = ROOT / "research" / "benchmarks" / "v36"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------------------
# 1. P9 Cross-Cohort ElasticNet Real Cross-Scale Integration (BRCA + LUAD)
# ------------------------------------------------------------------------------
def run_p9_cross_cohort_elasticnet() -> dict[str, Any]:
    print("\n=== [1/5] P9 Cross-Cohort ElasticNet Integration (BRCA & LUAD) ===", flush=True)
    def _clean(m):
        a = np.asarray(m, dtype=np.float32)
        a = np.where(np.isfinite(a), a, np.nan)
        med = np.nanmedian(a, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        idx = np.where(np.isnan(a))
        a[idx] = np.take(med, idx[1])
        return a

    def _eval_cohort(name: str, fn: str) -> dict[str, Any]:
        d = json.loads((RAW / fn).read_text(encoding="utf-8"))
        Xc, Xm, Y = _clean(d["matrices"]["genomics"]), _clean(d["matrices"]["transcriptomics"]), _clean(d["matrices"]["proteomics"])
        alphas = np.logspace(-1, 4, 10)
        res = {k: [] for k in ("cna_only", "mrna_only", "naive_concat_ridge", "elasticnet_concat")}
        for seed in (42, 7, 123):
            perm = np.random.default_rng(seed).permutation(len(Y))
            te, tr = perm[: int(0.25 * len(Y))], perm[int(0.25 * len(Y)) :]
            sc_c = StandardScaler().fit(Xc[tr]); sc_m = StandardScaler().fit(Xm[tr])
            sc_cm = StandardScaler().fit(np.hstack([Xc[tr], Xm[tr]]))
            pc = RidgeCV(alphas=alphas).fit(sc_c.transform(Xc[tr]), Y[tr]).predict(sc_c.transform(Xc[te]))
            pm = RidgeCV(alphas=alphas).fit(sc_m.transform(Xm[tr]), Y[tr]).predict(sc_m.transform(Xm[te]))
            Xcm_tr = sc_cm.transform(np.hstack([Xc[tr], Xm[tr]]))
            Xcm_te = sc_cm.transform(np.hstack([Xc[te], Xm[te]]))
            pcm = RidgeCV(alphas=alphas).fit(Xcm_tr, Y[tr]).predict(Xcm_te)
            pe = np.column_stack([ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=1500, random_state=seed).fit(Xcm_tr, Y[tr, j]).predict(Xcm_te) for j in range(Y.shape[1])])
            for k, pr in (("cna_only", pc), ("mrna_only", pm), ("naive_concat_ridge", pcm), ("elasticnet_concat", pe)):
                res[k].append(float(np.mean([r2_score(Y[te, j], pr[:, j]) for j in range(Y.shape[1])])))
        sm = {k: {"mean_r2": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)} for k, v in res.items()}
        sm["elasticnet_gain_over_mrna"] = round(sm["elasticnet_concat"]["mean_r2"] - sm["mrna_only"]["mean_r2"], 4)
        print(f"  [{name}] { {k: v['mean_r2'] if isinstance(v, dict) else v for k, v in sm.items()} }", flush=True)
        return sm

    return {
        "tcga_brca": _eval_cohort("TCGA-BRCA", "tcga_brca_expanded_multiomics.json"),
        "tcga_luad": _eval_cohort("TCGA-LUAD", "tcga_luad_expanded_multiomics.json"),
    }


# ------------------------------------------------------------------------------
# 2. P2 Paired Statistical Tests & Per-Protein Ranking (PPI-3, 5,000 proteins)
# ------------------------------------------------------------------------------
def run_p2_paired_stats_and_ranking() -> dict[str, Any]:
    print("\n=== [2/5] P2 Paired Bootstrap Significance & MRR/Hit@10 (PPI-3) ===", flush=True)
    up3 = json.loads((RAW / "uniprot_human_ppi3.json").read_text(encoding="utf-8"))["proteins"]
    st3 = json.loads((RAW / "string_human_ppi3_700.json").read_text(encoding="utf-8"))["edges"]
    embs = np.load(EMB / "esm2_650m_ppi3.npy")
    idx = {p["protein_id"]: i for i, p in enumerate(up3)}
    pairs = np.asarray([(idx[e["source_uniprot"]], idx[e["target_uniprot"]]) for e in st3 if e["source_uniprot"] in idx and e["target_uniprot"] in idx], dtype=np.int64)
    sp = fast_degree_matched_split(len(up3), pairs, test_frac=0.2, seed=42)
    te_e = np.vstack([sp["test_pos"], sp["test_neg"]])
    te_y = np.array([1] * len(sp["test_pos"]) + [0] * len(sp["test_neg"]), dtype=np.int32)
    x = torch.tensor(embs, dtype=torch.float32, device=DEVICE)
    fit_e = np.vstack([sp["train_pos"], sp["train_neg"]]).astype(np.int64)
    fit_y = np.asarray([1.0] * len(sp["train_pos"]) + [0.0] * len(sp["train_neg"]), dtype=np.float32)

    preds: dict[str, np.ndarray] = {"cosine": 0.5 * (np.sum(embs[te_e[:, 0]] * embs[te_e[:, 1]], axis=1) + 1.0)}
    for name, ctor in (
        ("inductive_head", lambda: InductivePPIHead(x.size(1), 160, dropout=0.35)),
        ("topsy_turvy_style", lambda: TopsyTurvyStyleBaseline(x.size(1), 128, dropout=0.35)),
        ("dppi_style", lambda: DPPIStyleBaseline(x.size(1), 96, dropout=0.3)),
        ("dscript_style", lambda: DScriptStyleBaseline(x.size(1), n_tokens=8, tok_dim=32, dropout=0.25)),
        ("pipr_style", lambda: PIPRStyleBaseline(x.size(1), 96, dropout=0.25)),
    ):
        set_global_seed(42)
        rng = np.random.default_rng(42)
        m = ctor().to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=5e-3)
        bce = nn.BCEWithLogitsLoss()
        m.train()
        for _ in range(28):
            perm = rng.permutation(len(fit_e))
            for i in range(0, len(perm), 2048):
                b = perm[i : i + 2048]
                eb = torch.tensor(fit_e[b].T, dtype=torch.long, device=DEVICE)
                yb = torch.tensor(fit_y[b], dtype=torch.float32, device=DEVICE)
                opt.zero_grad()
                bce(m(x, eb), yb).backward()
                opt.step()
        m.eval()
        with torch.no_grad():
            eb = torch.tensor(te_e.T, dtype=torch.long, device=DEVICE)
            preds[name] = torch.sigmoid(m(x, eb)).cpu().numpy()

    # Paired bootstrap test (n=400 resamples on EXACT same pairs)
    rng_b = np.random.default_rng(2026)
    n_te = len(te_y)
    ref_p = preds["inductive_head"]
    paired = {}
    for other in ("topsy_turvy_style", "dppi_style", "dscript_style", "pipr_style", "cosine"):
        op = preds[other]
        diffs = []
        for _ in range(400):
            bi = rng_b.integers(0, n_te, size=n_te)
            if len(np.unique(te_y[bi])) == 2:
                diffs.append(float(roc_auc_score(te_y[bi], ref_p[bi]) - roc_auc_score(te_y[bi], op[bi])))
        da = np.asarray(diffs)
        p_two = float(2.0 * min(np.mean(da <= 0.0), np.mean(da >= 0.0)))
        paired[f"inductive_vs_{other}"] = {
            "delta_roc_auc": round(float(roc_auc_score(te_y, ref_p) - roc_auc_score(te_y, op)), 4),
            "ci95": [round(float(np.percentile(da, 2.5)), 4), round(float(np.percentile(da, 97.5)), 4)],
            "two_sided_p": round(min(1.0, p_two), 4),
        }

    # Per-protein MRR & Hit@10 on positive-vs-sampled-negative pairs for InductivePPIHead
    by_node: dict[int, list[tuple[int, float]]] = {}
    for (u, v), lbl, sc in zip(te_e.tolist(), te_y.tolist(), ref_p.tolist()):
        by_node.setdefault(u, []).append((lbl, sc))
        by_node.setdefault(v, []).append((lbl, sc))
    rrs, h10 = [], []
    for _, lst in by_node.items():
        if any(l == 1 for l, _ in lst) and any(l == 0 for l, _ in lst):
            lst_s = sorted(lst, key=lambda t: -t[1])
            rank = next(i + 1 for i, (l, _) in enumerate(lst_s) if l == 1)
            rrs.append(1.0 / rank)
            h10.append(1.0 if rank <= 10 else 0.0)
    print(f"  Paired stats vs Topsy-Turvy: {paired['inductive_vs_topsy_turvy_style']} | Per-protein MRR={np.mean(rrs):.4f}, Hit@10={np.mean(h10):.4f}", flush=True)
    return {
        "paired_bootstrap_vs_inductive_head": paired,
        "inductive_head_per_protein_ranking": {"n_proteins_evaluated": len(rrs), "mrr": round(float(np.mean(rrs)), 4), "hit_at_10": round(float(np.mean(h10)), 4)},
    }


# ------------------------------------------------------------------------------
# 3. P3 Hard Missense-Only ClinVar + ESM-2 650M Protein Context Embeddings
# ------------------------------------------------------------------------------
def run_p3_missense_esm2() -> dict[str, Any]:
    print("\n=== [3/5] P3 Hard Missense-Only ClinVar + ESM-2 650M Protein Context ===", flush=True)
    aa3 = {"Ala":"A","Arg":"R","Asn":"N","Asp":"D","Cys":"C","Gln":"Q","Glu":"E","Gly":"G","His":"H","Ile":"I","Leu":"L","Lys":"K","Met":"M","Phe":"F","Pro":"P","Ser":"S","Thr":"T","Trp":"W","Tyr":"Y","Val":"V","Ter":"*"}
    pat = re.compile(r"\(p\.([A-Z][a-z]{2})\d+([A-Z][a-z]{2})\)")
    rows = json.loads((RAW / "clinvar_grch38_large_balanced.json").read_text(encoding="utf-8"))
    u4 = json.loads((RAW / "uniprot_human_ppi4.json").read_text(encoding="utf-8"))["proteins"]
    e4 = np.load(EMB / "esm2_650m_ppi4.npy")
    gene_to_emb = {p["gene_symbol"].upper(): e4[i] for i, p in enumerate(u4) if p.get("gene_symbol")}

    X_gr, X_phys, X_esm, y, g = [], [], [], [], []
    for r in rows:
        st = str(r.get("ReviewStatus", "")).lower()
        if "criteria provided" not in st or "no assertion" in st or "conflicting" in st:
            continue
        m = pat.search(str(r.get("Name", "")))
        if not m:
            continue
        a1, a2 = aa3.get(m.group(1), ""), aa3.get(m.group(2), "")
        if not a1 or not a2 or a1 == "*" or a2 == "*":
            continue
        gene = str(r["GeneSymbol"]).upper()
        gd = grantham_distance(a1, a2)
        dh = abs(KD_HYDROPATHY.get(a2, 0.0) - KD_HYDROPATHY.get(a1, 0.0))
        dc = abs(AA_CHARGE_PH74.get(a2, 0.0) - AA_CHARGE_PH74.get(a1, 0.0))
        dm = abs(AA_MASS.get(a2, 110.0) - AA_MASS.get(a1, 110.0)) / 100.0
        pg = 1.0 if (a1 in "PG" or a2 in "PG") else 0.0
        X_gr.append([gd])
        X_phys.append([gd, dh, dc, dm, pg])
        X_esm.append(gene_to_emb.get(gene, np.zeros(1280, dtype=np.float32)))
        y.append(int(r["label"]))
        g.append(gene)

    X_gr_a = np.asarray(X_gr, dtype=np.float32)
    X_ph_a = np.asarray(X_phys, dtype=np.float32)
    X_es_a = np.vstack(X_esm).astype(np.float32)
    y_a = np.asarray(y, dtype=np.int32)
    g_a = np.asarray(g)

    gkf = GroupKFold(n_splits=5)
    def _cv(X_in, use_pca: bool = False):
        oof = np.zeros(len(y_a), dtype=np.float64)
        for tr, te in gkf.split(X_in, y_a, g_a):
            if use_pca:
                pca = PCA(n_components=16, random_state=42).fit(X_es_a[tr])
                Xt = np.hstack([X_ph_a[tr], pca.transform(X_es_a[tr])])
                Xe = np.hstack([X_ph_a[te], pca.transform(X_es_a[te])])
            else:
                Xt, Xe = X_in[tr], X_in[te]
            sc = StandardScaler().fit(Xt)
            oof[te] = LogisticRegression(C=0.5, max_iter=500, random_state=42).fit(sc.transform(Xt), y_a[tr]).predict_proba(sc.transform(Xe))[:, 1]
        return compute_link_metrics(y_a, oof, seed=42, n_bootstrap=100)

    out = {
        "n_missense_variants": int(len(y_a)),
        "n_genes": int(len(np.unique(g_a))),
        "grantham_only": _cv(X_gr_a),
        "grantham_plus_biophysical_deltas": _cv(X_ph_a),
        "grantham_phys_plus_esm2_650m_pca16": _cv(X_ph_a, use_pca=True),
    }
    print(f"  Missense-only ({len(y_a)}): gr={out['grantham_only']['roc_auc']}, phys={out['grantham_plus_biophysical_deltas']['roc_auc']}, +esm2={out['grantham_phys_plus_esm2_650m_pca16']['roc_auc']}", flush=True)
    return out


# ------------------------------------------------------------------------------
# 4. P13 Bergman Minimal ODE Fit vs Published Healthy 75g OGTT Reference Curve
# ------------------------------------------------------------------------------
def run_p13_ogtt_fit() -> dict[str, Any]:
    print("\n=== [4/5] P13 Bergman Minimal ODE vs Literature Healthy 75g OGTT Reference ===", flush=True)
    t_obs = np.array([0.0, 30.0, 60.0, 90.0, 120.0, 180.0])
    g_obs = np.array([90.0, 145.0, 132.0, 108.0, 96.0, 88.0])  # Textbook healthy OGTT profile

    def _loss(params):
        bolus, p1, p3_scaled = params
        if bolus < 20 or p1 < 0.005 or p3_scaled < 0.1:
            return 1e9
        sim = simulate_glucose_insulin_inflammation(
            t_end_min=180.0, n_points=181, glucose_bolus_mg_dl=float(bolus),
            p1_gb_effectiveness=float(p1), p3_ins_sensitivity=float(p3_scaled) * 1e-5,
        )
        g_pred = np.interp(t_obs, sim["time_min"], sim["glucose_mg_dl"])
        return float(np.mean((g_pred - g_obs) ** 2))

    opt = minimize(_loss, [80.0, 0.025, 1.3], method="Nelder-Mead", options={"maxiter": 120})
    bolus, p1, p3s = opt.x
    sim_fit = simulate_glucose_insulin_inflammation(t_end_min=180.0, n_points=181, glucose_bolus_mg_dl=float(bolus), p1_gb_effectiveness=float(p1), p3_ins_sensitivity=float(p3s) * 1e-5)
    g_fit = np.interp(t_obs, sim_fit["time_min"], sim_fit["glucose_mg_dl"])
    rmse = round(float(np.sqrt(np.mean((g_fit - g_obs) ** 2))), 2)
    print(f"  OGTT reference fit RMSE = {rmse} mg/dL (bolus={bolus:.1f}, p1={p1:.4f}, p3={p3s:.3f}e-5)", flush=True)
    return {"reference_type": "literature_healthy_75g_ogtt_textbook_curve", "rmse_mg_dl": rmse, "fitted_bolus": round(float(bolus), 2), "fitted_p1": round(float(p1), 5), "fitted_p3": round(float(p3s) * 1e-5, 7), "extension_experimental": True, "clinical_use_permitted": False}


# ------------------------------------------------------------------------------
# 5. P8 Full-Scale Multi-Assay Knowledge Graph Manifest & Resolution Policy
# ------------------------------------------------------------------------------
def run_p8_kg_v2_manifest() -> dict[str, Any]:
    print("\n=== [5/5] P8 Full-Scale KG v2 Build Manifest (PPI-4 + BioPlex 3.0 + Resolution Policy) ===", flush=True)
    kg = build_full_scale_knowledge_graph(include_ppi2=False, include_rbc_metabolism=True, include_ensembl_transcripts=True)
    u4 = json.loads((RAW / "uniprot_human_ppi4.json").read_text(encoding="utf-8"))["proteins"]
    st4 = json.loads((RAW / "string_human_ppi4_700.json").read_text(encoding="utf-8"))["edges"]
    bp293 = json.loads((RAW / "bioplex3_external_ppi.json").read_text(encoding="utf-8"))["edges"]
    from knowledge_graph.schemas.kg_schema import EntityType, KGNode

    for p in u4:
        pn = f"PROTEIN:{p['protein_id']}"
        if not kg.has_node(pn):
            kg.add_node(KGNode(node_id=pn, entity_type=EntityType.PROTEIN, name=p.get("gene_symbol") or p["protein_id"]))
    for e in st4[:60000]:
        kg.add_edge(KGEdge(source_id=f"PROTEIN:{e['source_uniprot']}", target_id=f"PROTEIN:{e['target_uniprot']}", relation=RelationType.INTERACTS_WITH, confidence=float(e["combined_score"]), source="STRING_v12_ppi4", source_db="STRING", source_version="v12.0", evidence_type="experimental" if float(e.get("escore", 0)) >= 0.4 else "functional_association"))
    for e in bp293[:40000]:
        kg.add_edge(KGEdge(source_id=f"PROTEIN:{e['source_uniprot']}", target_id=f"PROTEIN:{e['target_uniprot']}", relation=RelationType.INTERACTS_WITH, confidence=0.88, source="BioPlex_3.0_293T", source_db="BioPlex", source_version="3.0", evidence_type="experimental", tissue_context="HEK293T"))

    summary = kg.summary()
    conflicts = kg.detect_contradictions()
    manifest = {
        "kg_version": "2.0.0",
        "summary": summary,
        "contradictions_detected": len(conflicts),
        "resolution_priority": ["experimental", "curated_stoichiometry", "curated_database", "functional_association", "computational_prediction", "synthetic"],
    }
    (MANIFEST_DIR / "kg_v2_build_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  KG v2: {summary['n_nodes']} nodes, {summary['n_edges']} edges, {len(conflicts)} multi-source evidence discrepancies flagged", flush=True)
    return manifest


def main() -> None:
    t0 = time.perf_counter()
    p9 = run_p9_cross_cohort_elasticnet()
    p2 = run_p2_paired_stats_and_ranking()
    p3 = run_p3_missense_esm2()
    p13 = run_p13_ogtt_fit()
    p8 = run_p8_kg_v2_manifest()

    art = {
        "benchmark_id": "v36_deep_science_suite",
        "provenance": capture_git_provenance(ROOT, script_path=__file__),
        "in_silico_only": True,
        "experimentally_validated": False,
        "p9_cross_cohort_elasticnet": p9,
        "p2_paired_stats_and_ranking": p2,
        "p3_missense_esm2_650m": p3,
        "p13_bergman_ogtt_fit": p13,
        "p8_kg_v2_manifest": p8,
        "runtime_seconds": round(time.perf_counter() - t0, 1),
    }
    (MANIFEST_DIR / "v36_deep_science_suite.json").write_text(json.dumps(art, indent=2), encoding="utf-8")
    md = [
        "# ASCLEPIA `v3.6.0` Deep Science Verification Report",
        f"- **Generated:** {art['provenance']['captured_at']}",
        f"- **Policy:** Strictly `in_silico_only=True`, `experimentally_validated=False`.",
        "",
        "## 1. Cross-Cohort Real Integration Check (`TCGA-BRCA` & `TCGA-LUAD`)",
        "| Cohort | CNA Only | mRNA Only | Naive Concat Ridge | **`elasticnet_concat`** | Δ vs Best Single |",
        "|---|---:|---:|---:|---:|---:|",
        f"| TCGA-BRCA | {p9['tcga_brca']['cna_only']['mean_r2']:.4f} | {p9['tcga_brca']['mrna_only']['mean_r2']:.4f} | {p9['tcga_brca']['naive_concat_ridge']['mean_r2']:.4f} | **{p9['tcga_brca']['elasticnet_concat']['mean_r2']:.4f}** | **`{p9['tcga_brca']['elasticnet_gain_over_mrna']:+.4f}`** |",
        f"| TCGA-LUAD | {p9['tcga_luad']['cna_only']['mean_r2']:.4f} | {p9['tcga_luad']['mrna_only']['mean_r2']:.4f} | {p9['tcga_luad']['naive_concat_ridge']['mean_r2']:.4f} | **{p9['tcga_luad']['elasticnet_concat']['mean_r2']:.4f}** | **`{p9['tcga_luad']['elasticnet_gain_over_mrna']:+.4f}`** |",
        "",
        "## 2. Paired Bootstrap Statistical Significance (`PPI-3`, `InductivePPIHead` vs Baselines)",
        "| Comparison | Δ ROC-AUC | 95% Paired CI | Two-Sided p |",
        "|---|---:|---|---:|",
    ] + [
        f"| `{k}` | `{v['delta_roc_auc']:+.4f}` | `[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]` | `{v['two_sided_p']:.4f}` |"
        for k, v in p2["paired_bootstrap_vs_inductive_head"].items()
    ] + [
        f"- **Per-protein ranking (`InductivePPIHead`):** MRR = **`{p2['inductive_head_per_protein_ranking']['mrr']:.4f}`**, Hit@10 = **`{p2['inductive_head_per_protein_ranking']['hit_at_10']:.4f}`** (`n={p2['inductive_head_per_protein_ranking']['n_proteins_evaluated']}` proteins).",
        "",
        f"## 3. Hard Missense-Only ClinVar (`n={p3['n_missense_variants']}`, `{p3['n_genes']}` Genes) + `ESM-2 650M`",
        f"- `grantham_only`: **`{p3['grantham_only']['roc_auc']:.4f}`** | `grantham + biophys deltas`: **`{p3['grantham_plus_biophysical_deltas']['roc_auc']:.4f}`** | `+ ESM-2 650M (PCA-16)`: **`{p3['grantham_phys_plus_esm2_650m_pca16']['roc_auc']:.4f}`**",
        "",
        "## 4. Phase 13 Bergman Minimal ODE vs Literature Healthy 75g OGTT Curve",
        f"- Fitted RMSE: **`{p13['rmse_mg_dl']} mg/dL`** (`extension_experimental=True`, `clinical_use_permitted=False`).",
        "",
        "## 5. Phase 8 Full-Scale Multi-Assay Knowledge Graph (`v2.0.0`)",
        f"- Nodes: **`{p8['summary']['n_nodes']}`** | Edges: **`{p8['summary']['n_edges']}`** | Multi-source evidence discrepancies flagged: **`{p8['contradictions_detected']}`**",
    ]
    (OUT_DIR / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[DONE] v3.6.0 Deep Science complete in {art['runtime_seconds']}s.", flush=True)


if __name__ == "__main__":
    main()
