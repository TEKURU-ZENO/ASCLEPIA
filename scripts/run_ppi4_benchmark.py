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

    gene_to_up = {p["gene_symbol"].upper(): p["protein_id"] for p in proteins if p.get("gene_symbol")}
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


def fast_degree_matched_split(
    n_nodes: int,
    pos_pairs: np.ndarray,
    *,
    cluster_ids: list[int] | None = None,
    test_frac: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Vectorized strict node-disjoint or cluster-disjoint split with training-degree-matched negatives (~0.5s for 200k edges)."""
    rng = np.random.default_rng(seed)
    if cluster_ids is not None:
        c_arr = np.asarray(cluster_ids, dtype=np.int64)
        uniq_c = rng.permutation(np.unique(c_arr))
        # Assign whole clusters until ~test_frac of nodes are held out
        sizes_c = np.bincount(c_arr)
        cum = np.cumsum(sizes_c[uniq_c])
        cut = int(np.searchsorted(cum, int(round(n_nodes * test_frac)))) + 1
        te_c = np.zeros(len(sizes_c), dtype=bool)
        te_c[uniq_c[:cut]] = True
        is_test = te_c[c_arr]
    else:
        perm = rng.permutation(n_nodes)
        is_test = np.zeros(n_nodes, dtype=bool)
        is_test[perm[: int(round(n_nodes * test_frac))]] = True

    u_all = pos_pairs[:, 0]
    v_all = pos_pairs[:, 1]
    tr_mask = (~is_test[u_all]) & (~is_test[v_all])
    te_mask = is_test[u_all] | is_test[v_all]
    tr_pos = pos_pairs[tr_mask]
    te_pos = pos_pairs[te_mask]

    # Packed 64-bit integer keys for O(1) vectorized collision check
    pos_keys = set((np.minimum(u_all, v_all).astype(np.int64) * n_nodes + np.maximum(u_all, v_all).astype(np.int64)).tolist())

    # Training-graph-only degrees (zero test leakage!)
    tr_deg = np.zeros(n_nodes, dtype=np.int32)
    np.add.at(tr_deg, tr_pos[:, 0], 1)
    np.add.at(tr_deg, tr_pos[:, 1], 1)

    tr_nodes = np.where(~is_test)[0]
    te_nodes = np.where(is_test)[0]

    # Fast vectorized train negatives (both endpoints in tr_nodes)
    def _sample_pairs_from(pool_a: np.ndarray, pool_b: np.ndarray, target: int) -> np.ndarray:
        out: list[tuple[int, int]] = []
        seen: set[int] = set()
        while len(out) < target:
            need = min((target - len(out)) * 2 + 500, 200_000)
            a = pool_a[rng.integers(0, len(pool_a), size=need)]
            b = pool_b[rng.integers(0, len(pool_b), size=need)]
            diff = a != b
            a, b = a[diff], b[diff]
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            keys = lo.astype(np.int64) * n_nodes + hi.astype(np.int64)
            for lv, hv, kv in zip(lo.tolist(), hi.tolist(), keys.tolist()):
                if kv not in pos_keys and kv not in seen:
                    seen.add(kv)
                    out.append((lv, hv))
                    if len(out) >= target:
                        break
        return np.asarray(out, dtype=np.int64)

    tr_neg = _sample_pairs_from(tr_nodes, tr_nodes, len(tr_pos))

    # Degree-matched inductive test negatives: match seen-endpoint training-degree bins
    s_degs = tr_deg[tr_nodes]
    q1 = max(1, int(np.percentile(s_degs, 33)))
    q2 = max(q1 + 1, int(np.percentile(s_degs, 66)))
    def _bins(d: np.ndarray) -> np.ndarray:
        return np.where(d == 0, 0, np.where(d <= q1, 1, np.where(d <= q2, 2, 3)))
    tr_node_bins = _bins(tr_deg)
    pools = {b: tr_nodes[tr_node_bins[tr_nodes] == b] for b in (0, 1, 2, 3)}

    uu_mask = is_test[te_pos[:, 0]] & is_test[te_pos[:, 1]]
    n_uu = int(uu_mask.sum())
    su_pos = te_pos[~uu_mask]
    seen_ep = np.where(~is_test[su_pos[:, 0]], su_pos[:, 0], su_pos[:, 1])
    seen_bins = tr_node_bins[seen_ep]

    neg_parts = []
    if n_uu > 0:
        neg_parts.append(_sample_pairs_from(te_nodes, te_nodes, n_uu))
    for b in (0, 1, 2, 3):
        cnt = int(np.sum(seen_bins == b))
        if cnt > 0:
            p_b = pools[b] if len(pools[b]) > 0 else tr_nodes
            neg_parts.append(_sample_pairs_from(p_b, te_nodes, cnt))
    te_neg = np.vstack(neg_parts)[: len(te_pos)]
    return {"train_pos": tr_pos, "train_neg": tr_neg, "test_pos": te_pos, "test_neg": te_neg}


def train_eval_inductive_minibatch(data, sp: dict[str, Any], seed: int, epochs: int = 20, batch_size: int = 4096) -> dict[str, Any]:
    """Mini-batch GPU trainer for InductivePPIHead scaling smoothly to 200k+ edges."""
    set_global_seed(seed)
    rng = np.random.default_rng(seed + 101)
    tr_pos = sp["train_pos"]
    tr_neg = sp["train_neg"]
    ip, in_ = rng.permutation(len(tr_pos)), rng.permutation(len(tr_neg))
    nv_p, nv_n = max(100, int(0.15 * len(tr_pos))), max(100, int(0.15 * len(tr_neg)))
    cal_e = np.vstack([tr_pos[ip[:nv_p]], tr_neg[in_[:nv_n]]])
    cal_y = np.asarray([1] * nv_p + [0] * nv_n, dtype=np.int32)
    fit_pos, fit_neg = tr_pos[ip[nv_p:]], tr_neg[in_[nv_n:]]

    x = data.x.to(DEVICE)
    fit_e = np.vstack([fit_pos, fit_neg]).astype(np.int64)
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
    def _logits_batched(arr: np.ndarray) -> np.ndarray:
        out = []
        with torch.no_grad():
            for i in range(0, len(arr), batch_size * 2):
                eb = torch.tensor(arr[i : i + batch_size * 2].T, dtype=torch.long, device=DEVICE)
                out.append(m(x, eb).cpu().numpy())
        return np.concatenate(out)

    T = fit_temperature_scaling(_logits_batched(cal_e), cal_y)
    te_e = np.vstack([sp["test_pos"], sp["test_neg"]])
    te_z = _logits_batched(te_e)
    te_y = np.array([1] * len(sp["test_pos"]) + [0] * len(sp["test_neg"]), dtype=np.int32)
    raw_p = 1.0 / (1.0 + np.exp(-np.clip(te_z, -40, 40)))
    cal_p = apply_temperature_scaling(te_z, T)
    return {
        "temperature": round(T, 4),
        "raw": compute_link_metrics(te_y, raw_p, seed=seed, n_bootstrap=50),
        "calibrated": compute_link_metrics(te_y, cal_p, seed=seed, n_bootstrap=50),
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
    cl_cache = RAW_DIR / "ppi4_clusters_k3_j025.json"
    if cl_cache.exists():
        cids = json.loads(cl_cache.read_text(encoding="utf-8"))
        print(f"PPI-4 loaded cached clusters: {len(set(cids))} clusters", flush=True)
    else:
        cids = chunked_cluster_kmer_jaccard(seqs, k=3, jaccard_threshold=0.25)
        cl_cache.write_text(json.dumps(cids), encoding="utf-8")
        print(f"PPI-4 loaded: {len(ids)} proteins, {len(func_edges)} functional / {len(phys_edges)} physical edges, {len(set(cids))} clusters ({time.perf_counter()-t_c:.1f}s)", flush=True)

    id_to_idx = {pid: i for i, pid in enumerate(ids)}
    func_pairs = np.asarray([(id_to_idx[a], id_to_idx[b]) for a, b, _ in func_edges if a in id_to_idx and b in id_to_idx], dtype=np.int64)
    phys_pairs = np.asarray([(id_to_idx[a], id_to_idx[b]) for a, b, _ in phys_edges if a in id_to_idx and b in id_to_idx], dtype=np.int64)

    class _EmbWrap:
        def __init__(self, arr: np.ndarray) -> None:
            self.x = torch.tensor(arr, dtype=torch.float32)

    data_wrap = _EmbWrap(embs)
    seeds = [42, 7, 123]
    summary = {}
    for split_mode in ("node_disjoint", "cluster_disjoint"):
        rows, cos_rocs = [], []
        for s in seeds:
            ts = time.perf_counter()
            sp = fast_degree_matched_split(
                len(ids), func_pairs, cluster_ids=cids if split_mode == "cluster_disjoint" else None, test_frac=0.2, seed=s
            )
            r = train_eval_inductive_minibatch(data_wrap, sp, s)
            rows.append(r)
            te_e = np.vstack([sp["test_pos"], sp["test_neg"]])
            te_y = np.array([1] * len(sp["test_pos"]) + [0] * len(sp["test_neg"]), dtype=np.int32)
            cos_sc = 0.5 * (np.sum(embs[te_e[:, 0]] * embs[te_e[:, 1]], axis=1) + 1.0)
            cos_r = compute_link_metrics(te_y, cos_sc, seed=s, n_bootstrap=0)["roc_auc"]
            cos_rocs.append(cos_r)
            print(f"    [{split_mode} seed={s}] ROC={r['calibrated']['roc_auc']} PR={r['calibrated']['pr_auc']} ECE {r['raw']['ece']}->{r['calibrated']['ece']} cos={cos_r} ({time.perf_counter()-ts:.1f}s)", flush=True)
        summary[split_mode] = {
            "inductive_head_roc_auc_mean": round(float(np.mean([r["calibrated"]["roc_auc"] for r in rows])), 4),
            "inductive_head_roc_auc_std": round(float(np.std([r["calibrated"]["roc_auc"] for r in rows])), 4),
            "inductive_head_pr_auc_mean": round(float(np.mean([r["calibrated"]["pr_auc"] for r in rows])), 4),
            "raw_ece_mean": round(float(np.mean([r["raw"]["ece"] for r in rows])), 4),
            "calibrated_ece_mean": round(float(np.mean([r["calibrated"]["ece"] for r in rows])), 4),
            "cosine_roc_auc_mean": round(float(np.mean(cos_rocs)), 4),
        }
        print(f"  [{split_mode} SUMMARY] {summary[split_mode]}", flush=True)

    # Physical subset (escore >= 0.4)
    pr_rows = []
    for s in seeds:
        ts = time.perf_counter()
        sp = fast_degree_matched_split(len(ids), phys_pairs, test_frac=0.2, seed=s)
        r = train_eval_inductive_minibatch(data_wrap, sp, s)
        pr_rows.append(r)
        print(f"    [physical seed={s}] ROC={r['calibrated']['roc_auc']} PR={r['calibrated']['pr_auc']} ECE={r['calibrated']['ece']} ({time.perf_counter()-ts:.1f}s)", flush=True)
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
