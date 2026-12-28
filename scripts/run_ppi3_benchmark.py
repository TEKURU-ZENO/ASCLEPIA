"""PPI-3 (5,000+ reviewed human Swiss-Prot proteins) benchmark runner.

Expects Colab T4 outputs placed at:
  - data/raw/real_world/uniprot_human_ppi3.json
  - data/embeddings/esm2_650m_ppi3.npy

Automatically fetches STRING v12 edges (functional >=700 + physical escore>=0.4) in chunks
if data/raw/real_world/string_human_ppi3_700.json does not exist yet (requires network once).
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.provenance.tracker import file_checksum
from engines.protein_engine.embeddings import ProteinEmbeddingExtractor
from engines.protein_engine.ppi import (
    apply_temperature_scaling,
    build_ppi_graph,
    cluster_disjoint_edge_split,
    cluster_sequences_by_kmer_identity,
    compute_link_metrics,
    fit_temperature_scaling,
    node_disjoint_edge_split,
)
from models.protein.ppi_gnn import GATPPI, GraphSAGEPPI, InductivePPIHead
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


def fetch_string_edges_chunked(proteins: list[dict[str, Any]], out_path: Path, chunk_size: int = 1000) -> list[dict[str, Any]]:
    if out_path.exists():
        data = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"Loaded cached STRING PPI-3 edges: {len(data['edges'])}", flush=True)
        return data["edges"]

    # Fetch via STRING v12 bulk API (send chunks of up to 1,000 genes; also note cross-chunk edges!)
    # STRING /api/json/network caps well around ~2,000 identifiers per call; try full list first, fallback to 1,500 chunks
    gene_to_up = {p["gene_symbol"]: p["protein_id"] for p in proteins}
    glist = sorted(gene_to_up.keys())
    print(f"Fetching STRING v12 network for {len(glist)} proteins...", flush=True)

    def _query(genes: list[str]) -> list[dict[str, Any]]:
        body = urllib.parse.urlencode(
            {"identifiers": "\r".join(genes), "species": 9606, "required_score": 700, "caller_identity": "asclepia_ppi3"}
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://string-db.org/api/json/network",
            data=body,
            headers={"User-Agent": "ASCLEPIA-Research/3.2", "Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8"))

    raw_edges: list[dict[str, Any]] = []
    try:
        raw_edges = _query(glist)
    except Exception as exc:
        print(f"  Full-batch query failed ({exc}); querying in chunks of {chunk_size}...", flush=True)
        for i in range(0, len(glist), chunk_size):
            raw_edges.extend(_query(glist[i : i + chunk_size]))

    edges, seen = [], set()
    phys = 0
    for e in raw_edges:
        ga, gb = e.get("preferredName_A", ""), e.get("preferredName_B", "")
        if ga in gene_to_up and gb in gene_to_up and ga != gb:
            ua, ub = gene_to_up[ga], gene_to_up[gb]
            pair = (min(ua, ub), max(ua, ub))
            if pair not in seen:
                seen.add(pair)
                escore = float(e.get("escore", 0.0))
                if escore >= 0.4:
                    phys += 1
                edges.append(
                    {
                        "source_uniprot": pair[0],
                        "target_uniprot": pair[1],
                        "combined_score": float(e.get("score", 0.7)),
                        "escore": escore,
                        "dscore": float(e.get("dscore", 0.0)),
                    }
                )
    out_path.write_text(json.dumps({"source": "STRING v12 (species=9606, combined_score>=700)", "edges": edges}), encoding="utf-8")
    print(f"Saved {len(edges)} functional edges ({phys} physical escore>=0.4) -> {out_path.name}", flush=True)
    return edges


def _eval_inductive_calibrated(data, sp: dict[str, Any], seed: int) -> dict[str, Any]:
    set_global_seed(seed)
    rng = np.random.default_rng(seed + 101)
    tr_pos, tr_neg = list(sp["train_pos"]), list(sp["train_neg"])
    ip, in_ = rng.permutation(len(tr_pos)), rng.permutation(len(tr_neg))
    nv_p, nv_n = max(10, int(0.2 * len(tr_pos))), max(10, int(0.2 * len(tr_neg)))
    cal_pos, fit_pos = [tr_pos[i] for i in ip[:nv_p]], [tr_pos[i] for i in ip[nv_p:]]
    cal_neg, fit_neg = [tr_neg[i] for i in in_[:nv_n]], [tr_neg[i] for i in in_[nv_n:]]

    x = data.x.to(DEVICE)
    fit_e = fit_pos + fit_neg
    fit_l = torch.tensor([[u for u, v in fit_e], [v for u, v in fit_e]], dtype=torch.long, device=DEVICE)
    fit_y = torch.tensor([1.0] * len(fit_pos) + [0.0] * len(fit_neg), device=DEVICE)

    m = InductivePPIHead(x.size(1), 128, dropout=0.4).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=1e-2)
    fn = nn.BCEWithLogitsLoss()
    m.train()
    for _ in range(100):
        opt.zero_grad()
        fn(m(x, fit_l), fit_y).backward()
        opt.step()
    m.eval()

    def _logits(es: list[tuple[int, int]]) -> np.ndarray:
        idx = torch.tensor([[u for u, v in es], [v for u, v in es]], dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            return m(x, idx).cpu().numpy()

    T = fit_temperature_scaling(_logits(cal_pos + cal_neg), np.array([1] * len(cal_pos) + [0] * len(cal_neg)))
    te_z = _logits(sp["test_pos"] + sp["test_neg"])
    te_y = np.array([1] * len(sp["test_pos"]) + [0] * len(sp["test_neg"]), dtype=np.int32)
    raw_p = 1.0 / (1.0 + np.exp(-np.clip(te_z, -40, 40)))
    cal_p = apply_temperature_scaling(te_z, T)
    return {
        "temperature": round(T, 4),
        "raw": compute_link_metrics(te_y, raw_p, seed=seed),
        "calibrated": compute_link_metrics(te_y, cal_p, seed=seed),
    }


def _eval_gnn(data, sp: dict[str, Any], arch: str, seed: int) -> dict[str, Any]:
    set_global_seed(seed)
    x = data.x.to(DEVICE)
    mp = sp["train_mp_edge_index"].to(DEVICE)
    tr_e = sp["train_pos"] + sp["train_neg"]
    tr_l = torch.tensor([[u for u, v in tr_e], [v for u, v in tr_e]], dtype=torch.long, device=DEVICE)
    tr_y = torch.tensor([1.0] * len(sp["train_pos"]) + [0.0] * len(sp["train_neg"]), device=DEVICE)
    if arch == "cosine":
        en = data.x.cpu().numpy()
        en = en / (np.linalg.norm(en, axis=1, keepdims=True) + 1e-8)
        sc = np.array([0.5 * (float(np.dot(en[u], en[v])) + 1.0) for u, v in sp["test_pos"] + sp["test_neg"]])
    else:
        m = GATPPI(x.size(1), 64, dropout=0.3).to(DEVICE) if arch == "gat" else GraphSAGEPPI(x.size(1), 64, dropout=0.3).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=2e-3)
        fn = nn.BCEWithLogitsLoss()
        m.train()
        for _ in range(90):
            opt.zero_grad()
            fn(m(x, mp, tr_l), tr_y).backward()
            opt.step()
        m.eval()
        idx = torch.tensor([[u for u, v in sp["test_pos"] + sp["test_neg"]], [v for u, v in sp["test_pos"] + sp["test_neg"]]], dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            sc = torch.sigmoid(m(x, mp, idx)).cpu().numpy()
    te_y = np.array([1] * len(sp["test_pos"]) + [0] * len(sp["test_neg"]), dtype=np.int32)
    return compute_link_metrics(te_y, sc, seed=seed)


def fast_cluster_kmer_jaccard(sequences: list[str], *, k: int = 3, jaccard_threshold: float = 0.25) -> list[int]:
    """Exact sparse matrix k-mer Jaccard greedy clustering (~1-2s for 5,000 proteins)."""
    from scipy.sparse import csr_matrix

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
    # Compute exact pairwise intersections in batches of 500 rows
    order = np.argsort(-sizes)
    cluster_ids = [-1] * n
    rep_list: list[int] = []
    # Fast incremental inverted-check via exact batch CSR intersection
    inter_mat = (X @ X.T).tocsr()
    for idx in order:
        i = int(idx)
        start, end = inter_mat.indptr[i], inter_mat.indptr[i + 1]
        nbrs = inter_mat.indices[start:end]
        vals = inter_mat.data[start:end]
        assigned = -1
        for nb, iv in zip(nbrs, vals):
            nb_i = int(nb)
            if nb_i == i or cluster_ids[nb_i] == -1:
                continue
            union = sizes[i] + sizes[nb_i] - iv
            if union > 0 and (iv / union) >= jaccard_threshold:
                assigned = cluster_ids[nb_i]
                break
        if assigned == -1:
            assigned = len(rep_list)
            rep_list.append(i)
        cluster_ids[i] = assigned
    return cluster_ids


def main() -> None:
    up_path = RAW_DIR / "uniprot_human_ppi3.json"
    emb_path = EMB_DIR / "esm2_650m_ppi3.npy"
    st_path = RAW_DIR / "string_human_ppi3_700.json"

    if not up_path.exists() or not emb_path.exists():
        print("Missing Colab T4 outputs:")
        if not up_path.exists():
            print(f"  - {up_path}")
        if not emb_path.exists():
            print(f"  - {emb_path}")
        print("\nDownload both files from Colab and place them at those exact paths, then re-run this script.")
        sys.exit(1)

    t0 = time.perf_counter()
    proteins = json.loads(up_path.read_text(encoding="utf-8"))["proteins"]
    embs = np.load(emb_path)
    assert len(proteins) == embs.shape[0], f"Row mismatch: {len(proteins)} proteins vs {embs.shape[0]} embeddings"
    raw_edges = fetch_string_edges_chunked(proteins, st_path)

    ids = [p["protein_id"] for p in proteins]
    seqs = [p["sequence"] for p in proteins]
    func_edges = [(e["source_uniprot"], e["target_uniprot"], float(e["combined_score"])) for e in raw_edges]
    phys_edges = [(e["source_uniprot"], e["target_uniprot"], float(e["escore"])) for e in raw_edges if float(e.get("escore", 0.0)) >= 0.4]

    t_c = time.perf_counter()
    cids = fast_cluster_kmer_jaccard(seqs, k=3, jaccard_threshold=0.25)
    print(f"PPI-3 loaded: {len(ids)} proteins, {len(func_edges)} functional / {len(phys_edges)} physical edges, {len(set(cids))} homology clusters (clustered in {time.perf_counter()-t_c:.1f}s)", flush=True)

    data_f, _, _ = build_ppi_graph(ids, embs, func_edges)
    seeds = [42, 7, 123]
    summary: dict[str, Any] = {}
    for split_mode in ("node_disjoint", "cluster_disjoint"):
        ind_rows, gat_rows, sage_rows, cos_rows = [], [], [], []
        for s in seeds:
            sp = (
                node_disjoint_edge_split(len(ids), data_f.edge_index, test_node_frac=0.25, seed=s, negative_strategy="degree_matched")
                if split_mode == "node_disjoint"
                else cluster_disjoint_edge_split(len(ids), data_f.edge_index, cids, test_node_frac=0.25, seed=s, negative_strategy="degree_matched")
            )
            ind_rows.append(_eval_inductive_calibrated(data_f, sp, s))
            gat_rows.append(_eval_gnn(data_f, sp, "gat", s))
            sage_rows.append(_eval_gnn(data_f, sp, "graphsage", s))
            cos_rows.append(_eval_gnn(data_f, sp, "cosine", s))
        summary[split_mode] = {
            "inductive_head_roc_auc_mean": round(float(np.mean([r["calibrated"]["roc_auc"] for r in ind_rows])), 4),
            "inductive_head_roc_auc_std": round(float(np.std([r["calibrated"]["roc_auc"] for r in ind_rows])), 4),
            "inductive_head_pr_auc_mean": round(float(np.mean([r["calibrated"]["pr_auc"] for r in ind_rows])), 4),
            "raw_ece_mean": round(float(np.mean([r["raw"]["ece"] for r in ind_rows])), 4),
            "calibrated_ece_mean": round(float(np.mean([r["calibrated"]["ece"] for r in ind_rows])), 4),
            "gat_roc_auc_mean": round(float(np.mean([r["roc_auc"] for r in gat_rows])), 4),
            "graphsage_roc_auc_mean": round(float(np.mean([r["roc_auc"] for r in sage_rows])), 4),
            "cosine_roc_auc_mean": round(float(np.mean([r["roc_auc"] for r in cos_rows])), 4),
        }
        print(f"  [{split_mode}] {summary[split_mode]}", flush=True)

    # Physical subset (escore >= 0.4)
    phys_out = None
    if len(phys_edges) >= 50:
        data_p, _, _ = build_ppi_graph(ids, embs, phys_edges)
        pr_rows = []
        for s in seeds:
            sp = node_disjoint_edge_split(len(ids), data_p.edge_index, test_node_frac=0.25, seed=s, negative_strategy="degree_matched")
            pr_rows.append(_eval_inductive_calibrated(data_p, sp, s))
        phys_out = {
            "n_edges": len(phys_edges),
            "inductive_head_roc_auc_mean": round(float(np.mean([r["calibrated"]["roc_auc"] for r in pr_rows])), 4),
            "inductive_head_roc_auc_std": round(float(np.std([r["calibrated"]["roc_auc"] for r in pr_rows])), 4),
            "calibrated_ece_mean": round(float(np.mean([r["calibrated"]["ece"] for r in pr_rows])), 4),
        }
        print(f"  [physical_escore_04] {phys_out}", flush=True)

    artifact = {
        "benchmark_id": "ppi3_colab_t4_scale",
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
    (MANIFEST_DIR / "ppi3_colab_t4_scale.json").write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    md = [
        f"# PPI-3 Scale Benchmark Report ({len(ids)} Reviewed Human Proteins, Colab T4 `ESM-2 650M`)",
        f"- **Generated:** {artifact['generated_at']}",
        f"- **Proteome Coverage (approx):** `{artifact['proteome_fraction_approx']*100:.1f}%` ({len(ids)} / ~20,400)",
        f"- **Edges:** `{len(func_edges)}` functional (`>=700`) / `{len(phys_edges)}` physical (`escore >= 0.4`)",
        f"- **Homology Clusters (`k=3, J>=0.25`):** `{len(set(cids))}`",
        "",
        "| Split | InductivePPIHead ROC-AUC | PR-AUC | Raw ECE | Calibrated ECE | GAT | GraphSAGE | Cosine |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sm, r in summary.items():
        md.append(
            f"| `{sm}` | {r['inductive_head_roc_auc_mean']} ± {r['inductive_head_roc_auc_std']} | {r['inductive_head_pr_auc_mean']} | "
            f"{r['raw_ece_mean']} | {r['calibrated_ece_mean']} | {r['gat_roc_auc_mean']} | {r['graphsage_roc_auc_mean']} | {r['cosine_roc_auc_mean']} |"
        )
    if phys_out:
        md.extend(["", f"- **Physical subset (`escore >= 0.4`, {phys_out['n_edges']} edges):** InductivePPIHead ROC-AUC = `{phys_out['inductive_head_roc_auc_mean']} ± {phys_out['inductive_head_roc_auc_std']}`, calibrated ECE = `{phys_out['calibrated_ece_mean']}`"])
    (REPORT_DIR / "ppi3_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved PPI-3 manifest & report in {artifact['runtime_seconds']}s.", flush=True)


if __name__ == "__main__":
    main()
