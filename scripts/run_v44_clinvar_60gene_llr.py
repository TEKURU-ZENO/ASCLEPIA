"""v4.4.0 (release_clean): Full 60-Gene ClinVar Missense ESM-2 650M Masked-Marginal LLR.

Combines uniprot_human_ppi4.json (22 genes) + uniprot_clinvar_missing_38.json (38 genes)
to cover ALL 60 ClinVar genes (exact WT residue verified, zero silent isoform errors!).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.experiment.schema import capture_git_provenance
from engines.genome_engine.variants import grantham_distance
from engines.protein_engine.ppi import compute_link_metrics
from engines.protein_engine.sequences import AA_CHARGE_PH74, AA_MASS, KD_HYDROPATHY

os.environ.setdefault("HF_HUB_OFFLINE", "1")
RAW = ROOT / "data" / "raw" / "real_world"
MANIFEST_DIR = ROOT / "research" / "results" / "manifests"
REPORT_DIR = ROOT / "research" / "benchmarks" / "v44"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    prov = capture_git_provenance(ROOT, script_path=__file__, require_clean=not args.allow_dirty)
    t0 = time.perf_counter()

    aa3 = {"Ala":"A","Arg":"R","Asn":"N","Asp":"D","Cys":"C","Gln":"Q","Glu":"E","Gly":"G","His":"H","Ile":"I","Leu":"L","Lys":"K","Met":"M","Phe":"F","Pro":"P","Ser":"S","Thr":"T","Trp":"W","Tyr":"Y","Val":"V"}
    pat = re.compile(r"\(p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)")
    rows = json.loads((RAW / "clinvar_grch38_large_balanced.json").read_text(encoding="utf-8"))
    g_to_seq: dict[str, str] = {}
    for fn in ("uniprot_human_ppi4.json", "uniprot_clinvar_missing_38.json"):
        p = RAW / fn
        if p.exists():
            for pr in json.loads(p.read_text(encoding="utf-8")).get("proteins", []):
                if pr.get("gene_symbol"):
                    g_to_seq.setdefault(pr["gene_symbol"].upper(), pr["sequence"])

    matched: list[dict[str, Any]] = []
    seen = set()
    mismatch = 0
    for r in rows:
        st = str(r.get("ReviewStatus", "")).lower()
        if "criteria provided" not in st or "no assertion" in st or "conflicting" in st:
            continue
        m = pat.search(str(r.get("Name", "")))
        if not m:
            continue
        a1, pos, a2 = aa3.get(m.group(1), ""), int(m.group(2)), aa3.get(m.group(3), "")
        gene = str(r["GeneSymbol"]).upper()
        seq = g_to_seq.get(gene)
        if not seq or not a1 or not a2 or a1 == a2:
            continue
        if pos < 1 or pos > len(seq) or seq[pos - 1] != a1:
            mismatch += 1
            continue
        key = (gene, pos, a1, a2)
        if key in seen:
            continue
        seen.add(key)
        matched.append({
            "gene": gene, "pos": pos, "wt": a1, "alt": a2, "y": int(r["label"]),
            "tier": "2_star" if "multiple submitters" in st else "1_star",
            "seq": seq,
        })

    n_genes = len({r["gene"] for r in matched})
    print(f"=== [v4.4] Full {n_genes}-Gene ClinVar Missense ESM-2 650M LLR: n={len(matched)} (mismatches={mismatch}) ===", flush=True)

    from transformers import AutoModelForMaskedLM, AutoTokenizer

    m_id = "facebook/esm2_t33_650M_UR50D"
    tok = AutoTokenizer.from_pretrained(m_id, local_files_only=True)
    mlm = AutoModelForMaskedLM.from_pretrained(m_id, local_files_only=True, dtype=torch.float16).to(DEVICE).eval()
    mask_id = tok.mask_token_id
    vocab = tok.get_vocab()

    half = 125  # 251-AA local window
    llrs = np.empty(len(matched), dtype=np.float32)
    bs = 16
    for i in range(0, len(matched), bs):
        chunk = matched[i : i + bs]
        wins, tpos = [], []
        for it in chunk:
            seq = it["seq"]
            p0 = it["pos"] - 1
            s, e = max(0, p0 - half), min(len(seq), p0 + half + 1)
            wins.append(seq[s:e])
            tpos.append((p0 - s) + 1)
        enc = tok(wins, padding=True, return_tensors="pt", add_special_tokens=True).to(DEVICE)
        for j, tp in enumerate(tpos):
            enc["input_ids"][j, tp] = mask_id
        with torch.no_grad():
            logits = mlm(**enc).logits
            for j, (it, tp) in enumerate(zip(chunk, tpos)):
                lp = torch.log_softmax(logits[j, tp].float(), dim=-1)
                llrs[i + j] = float(lp[vocab.get(it["alt"], 0)].item() - lp[vocab.get(it["wt"], 0)].item())
        if (i // bs) % 30 == 0:
            print(f"  scored {min(i + bs, len(matched))}/{len(matched)}...", flush=True)
    del mlm
    torch.cuda.empty_cache()

    y_a = np.asarray([r["y"] for r in matched], dtype=np.int32)
    g_a = np.asarray([r["gene"] for r in matched])
    t_a = np.asarray([r["tier"] for r in matched])
    gd_a = np.asarray([grantham_distance(r["wt"], r["alt"]) for r in matched], dtype=np.float32)
    phys_a = np.asarray([
        [grantham_distance(r["wt"], r["alt"]), abs(KD_HYDROPATHY.get(r["alt"], 0) - KD_HYDROPATHY.get(r["wt"], 0)),
         abs(AA_CHARGE_PH74.get(r["alt"], 0) - AA_CHARGE_PH74.get(r["wt"], 0)), abs(AA_MASS.get(r["alt"], 110) - AA_MASS.get(r["wt"], 110)) / 100.0,
         1.0 if (r["wt"] in "PG" or r["alt"] in "PG") else 0.0]
        for r in matched
    ], dtype=np.float32)

    raw_probs = 1.0 / (1.0 + np.exp(np.clip(llrs, -15, 15)))
    zs_raw = compute_link_metrics(y_a, raw_probs, seed=42, n_bootstrap=300)

    def _gcv(X_in: np.ndarray) -> dict[str, Any]:
        gkf = GroupKFold(n_splits=min(5, n_genes))
        oof = np.zeros(len(y_a), dtype=np.float32)
        for tr, te in gkf.split(X_in, y_a, g_a):
            sc = StandardScaler().fit(X_in[tr])
            oof[te] = LogisticRegression(max_iter=500, random_state=42).fit(sc.transform(X_in[tr]), y_a[tr]).predict_proba(sc.transform(X_in[te]))[:, 1]
        return compute_link_metrics(y_a, oof, seed=42, n_bootstrap=300)

    m_platt = _gcv((-llrs)[:, None])
    m_gr = _gcv(gd_a[:, None])
    m_phys = _gcv(phys_a)
    m_comb = _gcv(np.hstack([phys_a, (-llrs)[:, None]]))

    tiers = {
        tk: {"n": int((t_a == tk).sum()), **compute_link_metrics(y_a[t_a == tk], raw_probs[t_a == tk], seed=42, n_bootstrap=200)}
        for tk in ("1_star", "2_star")
        if (t_a == tk).sum() >= 20 and len(np.unique(y_a[t_a == tk])) == 2
    }

    art = {
        "benchmark_id": "v44_clinvar_60gene_full_llr",
        "provenance": prov,
        "n_verified_missense": len(matched),
        "n_genes": n_genes,
        "n_coordinate_mismatches_skipped": mismatch,
        "zero_shot_llr_raw": zs_raw,
        "platt_calibrated_llr_5fold_gene_disjoint": m_platt,
        "grantham_only_5fold_gene_disjoint": m_gr,
        "biophysical_deltas_5fold_gene_disjoint": m_phys,
        "combined_phys_plus_llr_5fold_gene_disjoint": m_comb,
        "tier_zero_shot_llr": tiers,
        "runtime_seconds": round(time.perf_counter() - t0, 1),
        "in_silico_only": True,
        "experimentally_validated": False,
        "clinical_use_permitted": False,
    }
    (MANIFEST_DIR / "v44_clinvar_60gene_full_llr.json").write_text(json.dumps(art, indent=2), encoding="utf-8")

    md = [
        "# ASCLEPIA `v4.4.0` Full 60-Gene ClinVar Missense `ESM-2 650M` LLR Report",
        f"- **Git Commit:** `{prov['git_commit']}` (`git_dirty={prov['git_dirty']}`, `run_grade={prov['run_grade']}`)",
        f"- **Coverage:** **`{len(matched)}` exact UniProt-verified missense SNVs across `{n_genes}` genes** (skipped `{mismatch}` coordinate mismatches)",
        f"- **Zero-shot raw LLR:** **`{zs_raw['roc_auc']:.4f}`** (PR `{zs_raw['pr_auc']:.4f}`, ECE `{zs_raw['ece']:.4f}`)",
        f"- **5-Fold Gene-Disjoint Platt-calibrated LLR:** **`{m_platt['roc_auc']:.4f}`** (**ECE `{m_platt['ece']:.4f}`**, Brier `{m_platt['brier_score']:.4f}`)",
        f"- **Baselines (5-fold gene-disjoint):** Grantham `{m_gr['roc_auc']:.4f}` | Biophys `{m_phys['roc_auc']:.4f}` | **Combined Phys+LLR `{m_comb['roc_auc']:.4f}`**",
    ]
    (REPORT_DIR / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[DONE] v4.4 ClinVar ({n_genes} genes, n={len(matched)}): raw={zs_raw['roc_auc']} -> Platt={m_platt['roc_auc']} (ECE {zs_raw['ece']}->{m_platt['ece']}) | Grantham={m_gr['roc_auc']} | Phys={m_phys['roc_auc']} | Comb={m_comb['roc_auc']}", flush=True)


if __name__ == "__main__":
    main()
