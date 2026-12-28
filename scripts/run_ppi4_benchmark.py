"""PPI-4 Full Human Proteome (~18,000-19,500 reviewed Swiss-Prot proteins) benchmark runner.

Expects Colab T4 outputs placed at:
  - data/raw/real_world/uniprot_human_ppi4.json
  - data/embeddings/esm2_650m_ppi4.npy

Uses:
  - Memory-safe chunked sparse-matrix exact k-mer Jaccard homology clustering
  - Mini-batch GPU training for InductivePPIHead on 100k+ edges (fits easily on 8.55 GB VRAM)
  - Strict endpoint-matched + training-degree-matched negatives, 3 seeds, inner-val temperature scaling
  - Separate functional (>=700) vs experimental physical (escore >= 0.4) evaluations
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.provenance.tracker import file_checksum
from engines.protein_engine.ppi import (
    apply_temperature_scaling,
    build_ppi_graph,
    cluster_disjoint_edge_split,
    compute_link_metrics,
    fit_temperature_scaling,
    node_disjoint_edge_split,
)
from models.protein.ppi_gnn import InductivePPIHead
from training.trainers.lifecycle import set_global_seed

RAW_DIR = ROOT / "data" / "raw" / "real_world"
EMB_DIR = ROOT / "data" / "embeddings"
MANIFEST_DIR = ROOT / "research" / "results" / "manifests"
REPORT_DIR = ROOT / "research" / "benchmarks" / "ppi"
for d in (MANIFEST_DIR, REPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def fetch_string_ppi4(proteins: list[dict[str, Any]], out_path: Path, score_threshold: int = 700) -> list[dict[str, Any]]:
    """Download full human STRING v12 proteome edges via public gzipped links file (fast & complete!) or API."""
    if out_path.exists():
        data = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"Loaded cached STRING PPI-4 edges: {len(data['edges'])}", flush=True)
        return data["edges"]

    # Map STRING ENSP/preferred gene names cleanly via official 9606.protein.info.v12.0 + links.detailed
    import gzip, io

    gene_to_up = {p["gene_symbol"].upper(): p["protein_id"] for p in proteins}
    print("Downloading STRING v12 human protein info (~1.5 MB)...", flush=True)
    info_url = "https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz"
    req_i = urllib.request.Request(info_url, headers={"User-Agent": "ASCLEPIA-PPI4/3.3"})
    with urllib.request.urlopen(req_i, timeout=90) as resp:
        raw_i = gzip.decompress(resp.read()).decode("utf-8", errors="ignore")
    sp_to_up: dict[str, str] = {}
    for ln in raw_i.splitlines()[1:]:
        cols = ln.split("\t")
        if len(cols) >= 2:
            up = gene_to_up.get(cols[1].upper())
            if up:
                sp_to_up[cols[0]] = up
    print(f"  Mapped {len(sp_to_up)}/{len(proteins)} human Swiss-Prot proteins to STRING v12 IDs.", flush=True)

    print("Downloading STRING v12 human links.detailed (~65 MB, captures 100% of proteome edges!)...", flush=True)
    links_url = "https://stringdb-downloads.org/download/protein.links.detailed.v12.0/9606.protein.links.detailed.v12.0.txt.gz"
    req_l = urllib.request.Request(links_url, headers={"User-Agent": "ASCLEPIA-PPI4/3.3"})
    edges, seen = [], set()
    phys = 0
    with urllib.request.urlopen(req_l, timeout=240) as resp:
        with gzip.GzipFile(fileobj=resp) as gz:
            header = gz.readline().decode("utf-8").strip().split()
            exp_idx = header.index("experimental")
            db_idx = header.index("database")
            comb_idx = header.index("combined_score")
            for raw_ln in gz:
                cols = raw_ln.decode("utf-8").split()
                comb = int(cols[comb_idx])
                if comb < score_threshold:
                    continue
                ua, ub = sp_to_up.get(cols[0]), sp_to_up.get(cols[1])
                if ua and ub and ua != ub:
                    pair = (min(ua, ub), max(ua, ub))
                    if pair not in seen:
                        seen.add(pair)
                        esc = int(cols[exp_idx]) / 1000.0
                        if esc >= 0.4:
                            phys += 1
                        edges.append(
                            {
                                "source_uniprot": pair[0],
                                "target_uniprot": pair[1],
                                "combined_score": comb / 1000.0,
                                "escore": esc,
                                "dscore": int(cols[db_idx]) / 1000.0,
                            }
                        )
    out_path.write_text(json.dumps({"source": "STRING v12.0 full links.detailed (9606, combined>=700)", "edges": edges}), encoding="utf-8")
    print(f"Saved {len(edges)} functional edges ({phys} physical escore>=0.4) -> {out_path.name}", flush=True)
    return edges


def chunked_cluster_kmer_jaccard(sequences: list[str], *, k: int = 3, jaccard_threshold: float = 0.25, batch_size: int = 1000) -> list[int]:
    """Memory-safe exact sparse k-mer Jaccard clustering for ~19k proteins."""
    n = len(sequences)
    vocab: dict[str, int] = {}
    rows, cols = [], []
    sizes = np.zeros(n, dtype=np.float32)
    for i, s in enumerate(sequences):
        u = s.strip().upper()
        ks = {u} if len(u) < k else {u[j : j + k] for j in range(len(u) - k + 1)}
        sizes[i] = float(len(ks))
        for km in ks:
            cid = vocab.get(km)
            if cid is None:
                cid = len(vocab)
                vocab[km] = cid
            rows.append(i)
            cols.append(cid)
    X = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, len(vocab)))
    XT = X.T.tocsr()

    # Build adjacency of pairs meeting Jaccard threshold using bounded batch matmuls
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        blk = (X[start:end] @ XT).tocoo()
        r_abs = blk.row + start
        c_abs = blk.col
        mask = c_abs > r_abs
        if not np.any(mask):
            continue
        ra, ca, iv = r_abs[mask], c_abs[mask], blk.data[mask]
        jacc = iv / np.maximum(sizes[ra] + sizes[ca] - iv, 1.0)
        hits = np.where(jacc >= jaccard_threshold)[0]
        for h in hits:
            union(int(ra[h]), int(ca[h]))
        if start % 4000 == 0:
            print(f"    clustering batch {end}/{n}...", flush=True)

    roots = {}
    cids = []
    for i in range(n):
        r = find(i)
        if r not in roots:
            roots[r] = len(roots)
        cids.append(roots[r])
    return cids


def train_eval_inductive_minibatch(data, sp: dict[str, Any], seed: int, epochs: int = 25, batch_size: int = 4096) -> dict[str, Any]:
    """Mini-batch GPU trainer for InductivePPIHead scaling smoothly to 200k+ edges."""
    set_global_seed(seed)
    rng = np.random.default_rng(seed + 101)
    tr_pos, tr_neg = list(sp["train_pos"]), list(sp["train_neg"])
    ip, in_ = rng.permutation(len(tr_pos)), rng.permutation(len(tr_neg))
    nv_p, nv_n = max(50, int(0.15 * len(tr_pos))), max(50, int(0.15 * len(tr_neg)))
    cal_pos, fit_pos = [tr_pos[i] for i in ip[:nv_p]], [tr_pos[i] for i in ip[nv_p:]]
    cal_neg, fit_neg = [tr_neg[i] for i in in_[:nv_n]], [tr_neg[i] for i in in_[nv_n:]]

    x = data.x.to(DEVICE)
    fit_e = np.asarray(fit_pos + fit_neg, dtype=np.int64)
    fit_y = np.asarray([1.0] * len(fit_pos) + [0.0] * len(fit_neg), dtype=np.float32)

    m = InductivePPIHead(x.size(1), 192, dropout=0.35).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=5e-3)
    fn = nn.BCEWithLogitsLoss()

    m.train()
    for _ in range(epochs):
        perm = rng.permutation(len(fit_e))
        for i in range(0, len(perm), batch_size):
            b = perm[i : i + batch_size]
            eb = torch.tensor(fit_e[b].T, dtype=torch.long, device=DEVICE)
            yb = torch.tensor(fit_y[b], dtype=torch.float32, device=DEVICE)
            opt.zero_grad()
            fn(m(x, eb), yb).backward()
            opt.step()

    m.eval()
    def _logits_batched(es: list[tuple[int, int]]) -> np.ndarray:
        arr = np.asarray(es, dtype=np.int64)
        out = []
        with torch.no_grad():
            for i in range(0, len(arr), batch_size * 2):
                eb = torch.tensor(arr[i : i + batch_size * 2].T, dtype=torch.long, device=DEVICE)
                out.append(m(x, eb).cpu().numpy())
        return np.concatenate(out)

    T = fit_temperature_scaling(_logits_batched(cal_pos + cal_neg), np.array([1] * len(cal_pos) + [0] * len(cal_neg)))
    te_z = _logits_batched(sp["test_pos"] + sp["test_neg"])
    te_y = np.array([1] * len(sp["test_pos"]) + [0] * len(sp["test_neg"]), dtype=np.int32)
    raw_p = 1.0 / (1.0 + np.exp(-np.clip(te_z, -40, 40)))
    cal_p = apply_temperature_scaling(te_z, T)
    return {
        "temperature": round(T, 4),
        "raw": compute_link_metrics(te_y, raw_p, seed=seed, n_bootstrap=100),
        "calibrated": compute_link_metrics(te_y, cal_p, seed=seed, n_bootstrap=100),
    }


def main() -> None:
    up_path = RAW_DIR / "uniprot_human_ppi4.json"
    emb_path = EMB_DIR / "esm2_650m_ppi4.npy"
    st_path = RAW_DIR / "string_human_ppi4_700.json"

    if not up_path.exists() or not emb_path.exists():
        print("Missing Colab T4 PPI-4 outputs:")
        for p in (up_path, emb_path):
            if not p.exists():
                print(f"  - {p}")
        sys.exit(1)

    t0 = time.perf_counter()
    proteins = json.loads(up_path.read_text(encoding="utf-8"))["proteins"]
    embs = np.load(emb_path)
    assert len(proteins) == embs.shape[0], f"Row mismatch: {len(proteins)} vs {embs.shape[0]}"
    raw_edges = fetch_string_ppi4(proteins, st_path)

    ids = [p["protein_id"] for p in proteins]
    seqs = [p["sequence"] for p in proteins]
    func_edges = [(e["source_uniprot"], e["target_uniprot"], float(e["combined_score"])) for e in raw_edges]
    phys_edges = [(e["source_uniprot"], e["target_uniprot"], float(e["escore"])) for e in raw_edges if float(e.get("escore", 0.0)) >= 0.4]

    t_c = time.perf_counter()
    cids = chunked_cluster_kmer_jaccard(seqs, k=3, jaccard_threshold=0.25)
    print(f"PPI-4 loaded: {len(ids)} proteins, {len(func_edges)} functional / {len(phys_edges)} physical edges, {len(set(cids))} clusters ({time.perf_counter()-t_c:.1f}s)", flush=True)

    data_f, _, _ = build_ppi_graph(ids, embs, func_edges)
    seeds = [42, 7, 123]
    summary = {}
    for split_mode in ("node_disjoint", "cluster_disjoint"):
        rows, cos_rocs = [], []
        for s in seeds:
            sp = (
                node_disjoint_edge_split(len(ids), data_f.edge_index, test_node_frac=0.2, seed=s, negative_strategy="degree_matched")
                if split_mode == "node_disjoint"
                else cluster_disjoint_edge_split(len(ids), data_f.edge_index, cids, test_node_frac=0.2, seed=s, negative_strategy="degree_matched")
            )
            rows.append(train_eval_inductive_minibatch(data_f, sp, s))
            te_e = sp["test_pos"] + sp["test_neg"]
            te_y = np.array([1] * len(sp["test_pos"]) + [0] * len(sp["test_neg"]), dtype=np.int32)
            u_idx = np.array([u for u, _ in te_e])
            v_idx = np.array([v for _, v in te_e])
            cos_sc = 0.5 * (np.sum(embs[u_idx] * embs[v_idx], axis=1) + 1.0)
            cos_rocs.append(compute_link_metrics(te_y, cos_sc, seed=s, n_bootstrap=0)["roc_auc"])
        summary[split_mode] = {
            "inductive_head_roc_auc_mean": round(float(np.mean([r["calibrated"]["roc_auc"] for r in rows])), 4),
            "inductive_head_roc_auc_std": round(float(np.std([r["calibrated"]["roc_auc"] for r in rows])), 4),
            "inductive_head_pr_auc_mean": round(float(np.mean([r["calibrated"]["pr_auc"] for r in rows])), 4),
            "raw_ece_mean": round(float(np.mean([r["raw"]["ece"] for r in rows])), 4),
            "calibrated_ece_mean": round(float(np.mean([r["calibrated"]["ece"] for r in rows])), 4),
            "cosine_roc_auc_mean": round(float(np.mean(cos_rocs)), 4),
        }
        print(f"  [{split_mode}] {summary[split_mode]}", flush=True)

    # Physical subset (escore >= 0.4)
    data_p, _, _ = build_ppi_graph(ids, embs, phys_edges)
    pr_rows = []
    for s in seeds:
        sp = node_disjoint_edge_split(len(ids), data_p.edge_index, test_node_frac=0.2, seed=s, negative_strategy="degree_matched")
        pr_rows.append(train_eval_inductive_minibatch(data_p, sp, s))
    phys_out = {
        "n_edges": len(phys_edges),
        "inductive_head_roc_auc_mean": round(float(np.mean([r["calibrated"]["roc_auc"] for r in pr_rows])), 4),
        "inductive_head_roc_auc_std": round(float(np.std([r["calibrated"]["roc_auc"] for r in pr_rows])), 4),
        "inductive_head_pr_auc_mean": round(float(np.mean([r["calibrated"]["pr_auc"] for r in pr_rows])), 4),
        "calibrated_ece_mean": round(float(np.mean([r["calibrated"]["ece"] for r in pr_rows])), 4),
    }
    print(f"  [physical_escore_04] {phys_out}", flush=True)

    artifact = {
        "benchmark_id": "ppi4_full_human_proteome",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_sha(),
        "n_proteins": len(ids),
        "proteome_fraction_approx": round(len(ids) / 20400.0, 4),
        "n_functional_edges": len(func_edges),
        "n_physical_edges_escore04": len(phys_edges),
        "n_homology_clusters": len(set(cids)),
        "dataset_provenance": {
            "uniprot_sha256": file_checksum(up_path),
            "string_sha256": file_checksum(st_path),
            "esm2_650m_emb_sha256": file_checksum(emb_path),
            "is_synthetic": False,
        },
        "functional_results_3seed_degree_matched": summary,
        "physical_escore_04_results_3seed": phys_out,
        "runtime_seconds": round(time.perf_counter() - t0, 1),
    }
    (MANIFEST_DIR / "ppi4_full_human_proteome.json").write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    md = [
        f"# PPI-4 Full Human Proteome Benchmark ({len(ids)} Reviewed Proteins, `{artifact['proteome_fraction_approx']*100:.1f}%` Coverage)",
        f"- **Generated:** {artifact['generated_at']}",
        f"- **Edges:** `{len(func_edges)}` functional (`>=700`) / `{len(phys_edges)}` physical (`escore >= 0.4`)",
        f"- **Homology Clusters (`k=3, J>=0.25`):** `{len(set(cids))}`",
        "",
        "| Split | InductivePPIHead ROC-AUC | PR-AUC | Raw ECE | Calibrated ECE | Cosine |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for sm, r in summary.items():
        md.append(f"| `{sm}` | {r['inductive_head_roc_auc_mean']} ± {r['inductive_head_roc_auc_std']} | {r['inductive_head_pr_auc_mean']} | {r['raw_ece_mean']} | {r['calibrated_ece_mean']} | {r['cosine_roc_auc_mean']} |")
    md.extend(["", f"- **Physical subset (`escore >= 0.4`, {phys_out['n_edges']} edges):** InductivePPIHead ROC-AUC = `{phys_out['inductive_head_roc_auc_mean']} ± {phys_out['inductive_head_roc_auc_std']}`, PR-AUC = `{phys_out['inductive_head_pr_auc_mean']}`, calibrated ECE = `{phys_out['calibrated_ece_mean']}`"])
    (REPORT_DIR / "ppi4_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved PPI-4 manifest & report in {artifact['runtime_seconds']}s.", flush=True)


if __name__ == "__main__":
    main()
