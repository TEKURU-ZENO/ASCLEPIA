"""Wave 2 Benchmarks:
- P3 (Protein Intelligence):
  * PPI-1 (250 proteins, ESM-2 650M): Transductive vs Inductive, Sequence-Only MLP, Physical (escore>=0.4) vs Functional (>=700).
  * PPI-2 (1,000 reviewed Swiss-Prot proteins, 2,141 functional / 995 physical): ESM-2 650M + biophysical_128d,
    strict node-disjoint AND homology-cluster-disjoint (k=3 Jaccard>=0.25) 3-seed degree-matched benchmarks.
  * PDB quality audit on all 4 real RCSB PDB structures.
- P4 (Genome & Evolution):
  * ClinVar review-status star filtering audit (clinvar_reviewed.json).
  * Identical gene-grouped missense SNV benchmark comparing Grantham vs k-mer DNA vs NT-500M (1,280-d CUDA fp16)
    with ROC-AUC, PR-AUC, Brier, ECE, and bootstrap 95% CI.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.provenance.tracker import file_checksum
from engines.genome_engine.embeddings import DNASequenceEncoder
from engines.genome_engine.variants import apply_cds_mutation, grantham_distance
from engines.protein_engine.embeddings import ProteinEmbeddingExtractor, analyze_pdb_text
from engines.protein_engine.ppi import (
    build_ppi_graph,
    cluster_disjoint_edge_split,
    cluster_sequences_by_kmer_identity,
    compute_link_metrics,
    node_disjoint_edge_split,
)
from models.protein.ppi_gnn import GATPPI, GraphSAGEPPI, InductivePPIHead
from training.trainers.lifecycle import set_global_seed

os.environ.setdefault("HF_HUB_OFFLINE", "1")
RAW_DIR = ROOT / "data" / "raw" / "real_world"
EMB_DIR = ROOT / "data" / "embeddings"
MANIFEST_DIR = ROOT / "research" / "results" / "manifests"
PPI_BENCH_DIR = ROOT / "research" / "benchmarks" / "ppi"
GEN_BENCH_DIR = ROOT / "research" / "benchmarks" / "genome"
for d in (EMB_DIR, MANIFEST_DIR, PPI_BENCH_DIR, GEN_BENCH_DIR):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _embed_esm2_650m(sequences: list[str], cache_path: Path, batch_size: int = 8) -> np.ndarray:
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape[0] == len(sequences):
            print(f"      Loaded cached ESM-2 650M embeddings: {cache_path.name} {arr.shape}", flush=True)
            return arr
    from transformers import AutoModel, AutoTokenizer

    model_id = "facebook/esm2_t33_650M_UR50D"
    print(f"      Computing ESM-2 650M embeddings for {len(sequences)} proteins on {DEVICE} (fp16)...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    mod = AutoModel.from_pretrained(model_id, local_files_only=True, torch_dtype=torch.float16).to(DEVICE)
    mod.eval()
    vecs: list[np.ndarray] = []
    t0 = time.perf_counter()
    for i in range(0, len(sequences), batch_size):
        batch = [s[:1022] for s in sequences[i : i + batch_size]]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(DEVICE)
        with torch.no_grad():
            out = mod(**enc).last_hidden_state.float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            # Exclude BOS/EOS tokens from mean pooling where length permits
            lengths = enc["attention_mask"].sum(dim=1)
            for j in range(out.size(0)):
                ln = int(lengths[j].item())
                if ln > 2:
                    v = out[j, 1 : ln - 1].mean(dim=0).cpu().numpy()
                else:
                    v = (out[j] * mask[j]).sum(dim=0).cpu().numpy() / max(float(mask[j].sum().item()), 1.0)
                v = v / (float(np.linalg.norm(v)) + 1e-8)
                vecs.append(v.astype(np.float32))
        if (i // batch_size) % 25 == 0:
            print(f"        ... {min(i + batch_size, len(sequences))}/{len(sequences)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    arr = np.vstack(vecs).astype(np.float32)
    np.save(cache_path, arr)
    del mod
    torch.cuda.empty_cache()
    print(f"      Saved {cache_path.name} {arr.shape} in {time.perf_counter() - t0:.1f}s", flush=True)
    return arr


def _eval_split(data, split: dict[str, Any], arch: str, seed: int, epochs: int = 120) -> dict[str, Any]:
    set_global_seed(seed)
    x = data.x.to(DEVICE)
    mp = split["train_mp_edge_index"].to(DEVICE)
    tr_e = split["train_pos"] + split["train_neg"]
    tr_l = torch.tensor([[u for u, v in tr_e], [v for u, v in tr_e]], dtype=torch.long, device=DEVICE)
    tr_y = torch.tensor([1.0] * len(split["train_pos"]) + [0.0] * len(split["train_neg"]), device=DEVICE)

    def _score_fn():
        if arch == "cosine":
            emb_np = data.x.cpu().numpy()
            en = emb_np / (np.linalg.norm(emb_np, axis=1, keepdims=True) + 1e-8)
            return lambda es: np.array([0.5 * (float(np.dot(en[u], en[v])) + 1.0) for u, v in es], dtype=np.float64)
        if arch == "seq_mlp":
            # Simple concat |u-v|, u*v logistic/MLP baseline without residual interaction layers
            emb_np = data.x.cpu().numpy()
            X_tr = np.vstack([np.concatenate([np.abs(emb_np[u] - emb_np[v]), emb_np[u] * emb_np[v]]) for u, v in tr_e])
            y_tr = np.array([1] * len(split["train_pos"]) + [0] * len(split["train_neg"]), dtype=np.int32)
            clf = MLPClassifier(hidden_layer_sizes=(64,), max_iter=120, random_state=seed, alpha=1e-2)
            clf.fit(X_tr, y_tr)
            def _sc(es):
                if not es:
                    return np.zeros(0)
                Xe = np.vstack([np.concatenate([np.abs(emb_np[u] - emb_np[v]), emb_np[u] * emb_np[v]]) for u, v in es])
                return clf.predict_proba(Xe)[:, 1]
            return _sc
        if arch == "gat":
            m: nn.Module = GATPPI(x.size(1), 64, dropout=0.3).to(DEVICE)
            lr, wd = 0.003, 2e-3
        elif arch == "graphsage":
            m = GraphSAGEPPI(x.size(1), 64, dropout=0.3).to(DEVICE)
            lr, wd = 0.003, 2e-3
        else:
            m = InductivePPIHead(x.size(1), 128, dropout=0.4).to(DEVICE)
            lr, wd = 0.002, 1e-2
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
        fn = nn.BCEWithLogitsLoss()
        m.train()
        for _ in range(epochs):
            opt.zero_grad()
            logits = m(x, tr_l) if arch == "inductive_head" else m(x, mp, tr_l)
            fn(logits, tr_y).backward()
            opt.step()
        m.eval()
        def _sc(es):
            if not es:
                return np.zeros(0)
            idx = torch.tensor([[u for u, v in es], [v for u, v in es]], dtype=torch.long, device=DEVICE)
            with torch.no_grad():
                raw = m(x, idx) if arch == "inductive_head" else m(x, mp, idx)
                return torch.sigmoid(raw).cpu().numpy()
        return _sc

    sc = _score_fn()
    def _pack(pos, neg):
        if not pos or not neg:
            return {"n_pos": len(pos), "n_neg": len(neg), "skipped": "empty"}
        y = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int32)
        return {"n_pos": len(pos), "n_neg": len(neg), **compute_link_metrics(y, sc(pos + neg), seed=seed)}

    return {
        "primary_any_unseen": _pack(split["test_pos"], split["test_neg"]),
        "seen_unseen": _pack(split["subgroups"]["seen_unseen"]["pos"], split["subgroups"]["seen_unseen"]["neg"]),
        "unseen_unseen": _pack(split["subgroups"]["unseen_unseen"]["pos"], split["subgroups"]["unseen_unseen"]["neg"]),
    }


def _agg(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    vals = [r[key]["roc_auc"] for r in rows if "roc_auc" in r[key]]
    prs = [r[key]["pr_auc"] for r in rows if "pr_auc" in r[key]]
    eces = [r[key]["ece"] for r in rows if "ece" in r[key]]
    briers = [r[key]["brier_score"] for r in rows if "brier_score" in r[key]]
    if not vals:
        return {"skipped": "empty"}
    return {
        "roc_auc_mean": round(float(np.mean(vals)), 4),
        "roc_auc_std": round(float(np.std(vals)), 4),
        "pr_auc_mean": round(float(np.mean(prs)), 4),
        "brier_mean": round(float(np.mean(briers)), 4),
        "ece_mean": round(float(np.mean(eces)), 4),
        "per_seed_roc_auc": vals,
    }


def _run_ppi_transductive_quick(data, seed: int = 42) -> dict[str, Any]:
    """Random edge-split transductive reference (clearly distinguished from inductive)."""
    set_global_seed(seed)
    all_pos = set()
    arr = data.edge_index.cpu().numpy()
    for i in range(arr.shape[1]):
        u, v = int(arr[0, i]), int(arr[1, i])
        if u != v:
            all_pos.add((min(u, v), max(u, v)))
    edges = sorted(all_pos)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(edges))
    n_te = max(4, int(0.2 * len(edges)))
    te_pos = [edges[i] for i in perm[:n_te]]
    tr_pos = [edges[i] for i in perm[n_te:]]
    n_nodes = data.x.size(0)
    def _neg(k):
        ns, seen = [], set()
        while len(ns) < k:
            a, b = int(rng.integers(0, n_nodes)), int(rng.integers(0, n_nodes))
            p = (min(a, b), max(a, b))
            if a != b and p not in all_pos and p not in seen:
                seen.add(p)
                ns.append(p)
        return ns
    tr_neg, te_neg = _neg(len(tr_pos)), _neg(len(te_pos))
    mp_u, mp_v = [], []
    for u, v in tr_pos:
        mp_u.extend([u, v])
        mp_v.extend([v, u])
    mp = torch.tensor([mp_u, mp_v], dtype=torch.long, device=DEVICE)
    x = data.x.to(DEVICE)
    tr_e = tr_pos + tr_neg
    tr_l = torch.tensor([[u for u, v in tr_e], [v for u, v in tr_e]], dtype=torch.long, device=DEVICE)
    tr_y = torch.tensor([1.0] * len(tr_pos) + [0.0] * len(tr_neg), device=DEVICE)
    te_e = te_pos + te_neg
    te_l = torch.tensor([[u for u, v in te_e], [v for u, v in te_e]], dtype=torch.long, device=DEVICE)
    te_y = np.array([1] * len(te_pos) + [0] * len(te_neg), dtype=np.int32)
    out = {}
    for arch in ("graphsage", "gat", "inductive_head"):
        set_global_seed(seed)
        m = InductivePPIHead(x.size(1), 128, dropout=0.4).to(DEVICE) if arch == "inductive_head" else (GATPPI(x.size(1), 64, dropout=0.3).to(DEVICE) if arch == "gat" else GraphSAGEPPI(x.size(1), 64, dropout=0.3).to(DEVICE))
        opt = torch.optim.AdamW(m.parameters(), lr=0.002 if arch == "inductive_head" else 0.003, weight_decay=2e-3)
        fn = nn.BCEWithLogitsLoss()
        m.train()
        for _ in range(100):
            opt.zero_grad()
            logits = m(x, tr_l) if arch == "inductive_head" else m(x, mp, tr_l)
            fn(logits, tr_y).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            raw = m(x, te_l) if arch == "inductive_head" else m(x, mp, te_l)
            sc = torch.sigmoid(raw).cpu().numpy()
        out[arch] = compute_link_metrics(te_y, sc, seed=seed)
    return out


def run_p3_protein() -> dict[str, Any]:
    print("\n=== [P3] Protein Intelligence Benchmarks ===", flush=True)
    seeds = [42, 7, 123]
    archs = ("cosine", "seq_mlp", "graphsage", "gat", "inductive_head")

    # --- 1. PPI-1 (250 proteins): physical (escore>=0.4) vs functional (>=700) + transductive ---
    up1 = json.loads((RAW_DIR / "uniprot_human_expanded.json").read_text(encoding="utf-8"))["proteins"]
    st1 = json.loads((RAW_DIR / "string_human_expanded_700.json").read_text(encoding="utf-8"))["edges"]
    ids1 = [p["protein_id"] for p in up1]
    e1_650 = _embed_esm2_650m([p["sequence"] for p in up1], EMB_DIR / "esm2_t33_650M_1280d_250.npy")
    edges1_func = [(e["source_uniprot"], e["target_uniprot"], float(e["combined_score"])) for e in st1]
    edges1_phys = [(e["source_uniprot"], e["target_uniprot"], float(e["escore"])) for e in st1 if float(e.get("escore", 0.0)) >= 0.4]

    ppi1_out: dict[str, Any] = {"n_proteins": len(ids1), "n_functional_edges": len(edges1_func), "n_physical_edges_escore04": len(edges1_phys)}
    for label, edge_list in (("functional_700", edges1_func), ("physical_escore_04", edges1_phys)):
        data, _, _ = build_ppi_graph(ids1, e1_650, edge_list)
        if label == "functional_700":
            ppi1_out["transductive_reference_seed42"] = _run_ppi_transductive_quick(data, seed=42)
        rows_by_arch: dict[str, list[dict[str, Any]]] = {a: [] for a in archs}
        for s in seeds:
            sp = node_disjoint_edge_split(data.x.size(0), data.edge_index, test_node_frac=0.25, seed=s, negative_strategy="degree_matched")
            for a in archs:
                rows_by_arch[a].append(_eval_split(data, sp, a, s))
        ppi1_out[label] = {a: {"primary_any_unseen": _agg(rows_by_arch[a], "primary_any_unseen"), "seen_unseen": _agg(rows_by_arch[a], "seen_unseen"), "unseen_unseen": _agg(rows_by_arch[a], "unseen_unseen")} for a in archs}
        print(f"  PPI-1 {label}: inductive_head={ppi1_out[label]['inductive_head']['primary_any_unseen']['roc_auc_mean']}, seq_mlp={ppi1_out[label]['seq_mlp']['primary_any_unseen']['roc_auc_mean']}, gat={ppi1_out[label]['gat']['primary_any_unseen']['roc_auc_mean']}", flush=True)

    # --- 2. PPI-2 (1,000 reviewed Swiss-Prot proteins): Node-disjoint AND Cluster-disjoint ---
    up2 = json.loads((RAW_DIR / "uniprot_human_ppi2.json").read_text(encoding="utf-8"))["proteins"]
    st2 = json.loads((RAW_DIR / "string_human_ppi2_700.json").read_text(encoding="utf-8"))["edges"]
    ids2 = [p["protein_id"] for p in up2]
    seqs2 = [p["sequence"] for p in up2]
    edges2_func = [(e["source_uniprot"], e["target_uniprot"], float(e["combined_score"])) for e in st2]
    edges2_phys = [(e["source_uniprot"], e["target_uniprot"], float(e["escore"])) for e in st2 if float(e.get("escore", 0.0)) >= 0.4]

    e2_650 = _embed_esm2_650m(seqs2, EMB_DIR / "esm2_t33_650M_1280d_ppi2_1000.npy", batch_size=8)
    e2_bio = ProteinEmbeddingExtractor(embedding_dim=128, use_pretrained_if_cached=False).embed_batch(seqs2)
    cids = cluster_sequences_by_kmer_identity(seqs2, k=3, jaccard_threshold=0.25)
    n_clusters = len(set(cids))
    print(f"  PPI-2 homology clustering (k=3, Jaccard>=0.25): {len(seqs2)} proteins -> {n_clusters} clusters", flush=True)

    ppi2_out: dict[str, Any] = {
        "n_proteins": len(ids2),
        "n_functional_edges": len(edges2_func),
        "n_physical_edges_escore04": len(edges2_phys),
        "n_homology_clusters_k3_j025": n_clusters,
        "proteome_fraction_approx": round(len(ids2) / 20400.0, 4),
    }
    for enc_name, emb in (("biophysical_128d", e2_bio), ("esm2_t33_650M_1280d", e2_650)):
        data_f, _, _ = build_ppi_graph(ids2, emb, edges2_func)
        enc_res: dict[str, Any] = {}
        for split_mode in ("node_disjoint", "cluster_disjoint"):
            rows_by_arch = {a: [] for a in archs}
            for s in seeds:
                sp = (
                    node_disjoint_edge_split(data_f.x.size(0), data_f.edge_index, test_node_frac=0.25, seed=s, negative_strategy="degree_matched")
                    if split_mode == "node_disjoint"
                    else cluster_disjoint_edge_split(data_f.x.size(0), data_f.edge_index, cids, test_node_frac=0.25, seed=s, negative_strategy="degree_matched")
                )
                for a in archs:
                    rows_by_arch[a].append(_eval_split(data_f, sp, a, s, epochs=100))
            enc_res[split_mode] = {a: {"primary_any_unseen": _agg(rows_by_arch[a], "primary_any_unseen"), "seen_unseen": _agg(rows_by_arch[a], "seen_unseen"), "unseen_unseen": _agg(rows_by_arch[a], "unseen_unseen")} for a in archs}
            print(f"  PPI-2 {enc_name} [{split_mode}]: inductive_head={enc_res[split_mode]['inductive_head']['primary_any_unseen']['roc_auc_mean']}, seq_mlp={enc_res[split_mode]['seq_mlp']['primary_any_unseen']['roc_auc_mean']}, gat={enc_res[split_mode]['gat']['primary_any_unseen']['roc_auc_mean']}, cosine={enc_res[split_mode]['cosine']['primary_any_unseen']['roc_auc_mean']}", flush=True)
        ppi2_out[enc_name] = enc_res

    # Physical edges on PPI-2 with ESM-2 650M
    data_p2, _, _ = build_ppi_graph(ids2, e2_650, edges2_phys)
    phys_rows = {a: [] for a in archs}
    for s in seeds:
        sp = node_disjoint_edge_split(data_p2.x.size(0), data_p2.edge_index, test_node_frac=0.25, seed=s, negative_strategy="degree_matched")
        for a in archs:
            phys_rows[a].append(_eval_split(data_p2, sp, a, s, epochs=100))
    ppi2_out["physical_escore_04_esm2_650m_node_disjoint"] = {a: {"primary_any_unseen": _agg(phys_rows[a], "primary_any_unseen")} for a in archs}
    print(f"  PPI-2 physical_escore_04 (ESM-2 650M): inductive_head={ppi2_out['physical_escore_04_esm2_650m_node_disjoint']['inductive_head']['primary_any_unseen']['roc_auc_mean']}", flush=True)

    # --- 3. PDB Structure Quality Audit ---
    pdb_dir = RAW_DIR / "pdb"
    pdb_audit = {}
    for pfile in sorted(pdb_dir.glob("*.pdb")):
        pdb_audit[pfile.stem] = analyze_pdb_text(pfile.read_text(encoding="utf-8"), source_provenance=f"RCSB PDB ({pfile.stem.split('_')[-1]})")

    artifact = {
        "benchmark_id": "ppi_wave2_complete",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_sha(),
        "dataset_provenance": {
            "ppi1_uniprot_sha256": file_checksum(RAW_DIR / "uniprot_human_expanded.json"),
            "ppi1_string_sha256": file_checksum(RAW_DIR / "string_human_expanded_700.json"),
            "ppi2_uniprot_sha256": file_checksum(RAW_DIR / "uniprot_human_ppi2.json"),
            "ppi2_string_sha256": file_checksum(RAW_DIR / "string_human_ppi2_700.json"),
            "is_synthetic": False,
            "is_fixture": False,
        },
        "ppi1_250": ppi1_out,
        "ppi2_1000": ppi2_out,
        "pdb_quality_audit": pdb_audit,
    }
    (MANIFEST_DIR / "ppi_wave2_complete.json").write_text(json.dumps(artifact, indent=2), encoding="utf-8")

    # Write concise report
    md = [
        "# Wave 2 Protein Intelligence Benchmark Report (P3)",
        f"- **Generated:** {artifact['generated_at']}",
        f"- **Commit:** `{artifact['git_commit'][:7]}`",
        "- **Evaluation Protocol:** Strict node-disjoint & k-mer homology-cluster-disjoint (`k=3, Jaccard >= 0.25`), endpoint-matched + training-degree-matched negatives, 3 seeds `[42, 7, 123]`.",
        "- **Important:** STRING `combined_score >= 700` denotes *functional association*, whereas `escore >= 0.4` isolates *experimental/physical evidence*.",
        "",
        "## PPI-2 Scale (1,000 Reviewed Human Swiss-Prot Proteins, Degree-Matched)",
        "| Encoder | Split | Model | ROC-AUC (mean ± std) | PR-AUC | ECE |",
        "|---|---|---|---|---|---|",
    ]
    for enc in ("biophysical_128d", "esm2_t33_650M_1280d"):
        for sm in ("node_disjoint", "cluster_disjoint"):
            for a in archs:
                m = ppi2_out[enc][sm][a]["primary_any_unseen"]
                md.append(f"| `{enc}` | `{sm}` | `{a}` | {m['roc_auc_mean']} ± {m['roc_auc_std']} | {m['pr_auc_mean']} | {m['ece_mean']} |")
    md.extend([
        "",
        "## PPI-2 Physical Subset (`escore >= 0.4`, 995 edges, `ESM-2 650M`)",
        "| Model | ROC-AUC (mean ± std) | PR-AUC | ECE |",
        "|---|---|---|---|",
    ])
    for a in archs:
        m = ppi2_out["physical_escore_04_esm2_650m_node_disjoint"][a]["primary_any_unseen"]
        md.append(f"| `{a}` | {m['roc_auc_mean']} ± {m['roc_auc_std']} | {m['pr_auc_mean']} | {m['ece_mean']} |")
    md.extend([
        "",
        "## PDB Quality Audit (4 Real RCSB Structures)",
        "| Structure | Residues | Chains | Resolution (Å) | Gaps | High B-factor % | Quality Pass |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for name, q in pdb_audit.items():
        md.append(f"| `{name}` | {q['n_residues']} | {q['n_chains']} | {q['resolution_angstrom']} | {q['missing_residue_gaps']} | {q['high_bfactor_fraction']*100:.1f}% | `{q['quality_pass']}` |")
    (PPI_BENCH_DIR / "wave2_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return artifact


def run_p4_genome() -> dict[str, Any]:
    print("\n=== [P4] Genome & Evolution ClinVar Benchmark ===", flush=True)
    # 1. Review status audit
    crev = json.loads((RAW_DIR / "clinvar_reviewed.json").read_text(encoding="utf-8"))["variants"]
    status_counts = Counter(v.get("review_status") or "missing" for v in crev)
    star_ge1 = [v for v in crev if "criteria provided" in (v.get("review_status") or "") and "conflicting" not in (v.get("review_status") or "")]
    star_ge2 = [v for v in crev if "multiple submitters" in (v.get("review_status") or "")]
    print(f"  ClinVar reviewed audit: total={len(crev)}, >=1 star no-conflict={len(star_ge1)}, >=2 star={len(star_ge2)}", flush=True)

    # 2. Map real missense ClinVar variants from clinvar_expanded.json onto full-length Ensembl CDS
    cds_data = json.loads((RAW_DIR / "ensembl_human_cds.json").read_text(encoding="utf-8"))["transcripts"]
    cexp = json.loads((RAW_DIR / "clinvar_expanded.json").read_text(encoding="utf-8"))["variants"]
    pat = re.compile(r"c\.(\d+)([ACGT])>([ACGT])")
    # Build review status lookup by clinvar_uid
    rev_lookup = {v["clinvar_uid"]: v.get("review_status", "unknown") for v in crev}

    rows = []
    seen_keys = set()
    for v in cexp:
        gene = v.get("gene", "").upper()
        if gene not in cds_data:
            continue
        sig = (v.get("clinical_significance") or "").lower()
        if "pathogenic" in sig and "conflicting" not in sig:
            y = 1
        elif "benign" in sig and "conflicting" not in sig:
            y = 0
        else:
            continue
        m = pat.search(v.get("title", ""))
        if not m:
            continue
        pos, ref, alt = int(m.group(1)), m.group(2), m.group(3)
        cds = cds_data[gene]["cds"]
        if pos < 1 or pos > len(cds) or cds[pos - 1] != ref:
            continue
        key = (gene, pos, ref, alt)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        try:
            ann = apply_cds_mutation(cds, pos, ref, alt)
        except Exception:
            continue
        rows.append({
            "gene": gene,
            "pos": pos,
            "ref": ref,
            "alt": alt,
            "y": y,
            "consequence": ann["consequence"],
            "grantham": float(ann["grantham_distance"]),
            "review_status": rev_lookup.get(v.get("clinvar_uid"), "not_in_reviewed_sample"),
            "cds_wt": cds,
            "cds_alt": ann["mutated_cds"],
        })

    print(f"  Mapped exact CDS ClinVar SNVs: {len(rows)} (pathogenic={sum(r['y'] for r in rows)}, benign={len(rows)-sum(r['y'] for r in rows)})", flush=True)
    if len(rows) < 20:
        return {"error": "insufficient_mapped_variants", "n_mapped": len(rows)}

    # Feature 1: Grantham distance
    X_gr = np.array([[r["grantham"], 1.0 if "stop" in r["consequence"] else 0.0] for r in rows], dtype=np.float32)

    # Feature 2: local k-mer DNA encoder delta around variant window (201 bp)
    def _window(seq: str, pos_1idx: int, half: int = 100) -> str:
        s = max(0, pos_1idx - 1 - half)
        e = min(len(seq), pos_1idx - 1 + half + 1)
        return seq[s:e]

    kenc = DNASequenceEncoder(kmer_size=4, embedding_dim=64, use_pretrained_if_cached=False)
    X_km = []
    for r in rows:
        w1 = _window(r["cds_wt"], r["pos"])
        w2 = _window(r["cds_alt"], r["pos"])
        e1, e2 = kenc.embed_one(w1), kenc.embed_one(w2)
        cs = 1.0 - float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-8))
        X_km.append(np.concatenate([e2 - e1, [cs, r["grantham"] / 215.0]]))
    X_km = np.vstack(X_km).astype(np.float32)

    # Feature 3: NT-500M human ref (native EsmModel, fp16 CUDA) window embedding delta
    nt_id = "InstaDeepAI/nucleotide-transformer-500m-human-ref"
    print(f"  Computing {nt_id} deltas for {len(rows)} variants on {DEVICE}...", flush=True)
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(nt_id, local_files_only=True)
    nt = AutoModel.from_pretrained(nt_id, local_files_only=True, torch_dtype=torch.float16).to(DEVICE)
    nt.eval()

    def _nt_embed_batch(seqs: list[str], bs: int = 16) -> np.ndarray:
        out_v = []
        for i in range(0, len(seqs), bs):
            b = seqs[i : i + bs]
            enc = tok(b, return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEVICE)
            with torch.no_grad():
                hs = nt(**enc).last_hidden_state.float()
                mk = enc["attention_mask"].unsqueeze(-1).float()
                v = (hs * mk).sum(dim=1) / torch.clamp(mk.sum(dim=1), min=1.0)
                v = v / (torch.norm(v, dim=1, keepdim=True) + 1e-8)
                out_v.append(v.cpu().numpy())
        return np.vstack(out_v).astype(np.float32)

    wt_wins = [_window(r["cds_wt"], r["pos"], 90) for r in rows]
    alt_wins = [_window(r["cds_alt"], r["pos"], 90) for r in rows]
    nt_wt = _nt_embed_batch(wt_wins)
    nt_alt = _nt_embed_batch(alt_wins)
    del nt
    torch.cuda.empty_cache()
    nt_cos = 1.0 - np.sum(nt_wt * nt_alt, axis=1)
    nt_l2 = np.linalg.norm(nt_alt - nt_wt, axis=1)
    X_nt = np.hstack([nt_alt - nt_wt, nt_cos[:, None], nt_l2[:, None], X_gr / np.array([215.0, 1.0])])

    # Strict gene-grouped evaluation (leave-one-gene-out style across 2-gene held-out folds)
    genes = sorted({r["gene"] for r in rows})
    y_all = np.array([r["y"] for r in rows], dtype=np.int32)
    gene_arr = np.array([r["gene"] for r in rows])

    def _eval_gene_grouped(X: np.ndarray, name: str) -> dict[str, Any]:
        oof_p = np.zeros(len(rows), dtype=np.float64)
        used = np.zeros(len(rows), dtype=bool)
        for g in genes:
            te = gene_arr == g
            tr = ~te
            if len(np.unique(y_all[tr])) < 2 or te.sum() == 0:
                continue
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=0.5 if X.shape[1] > 100 else 1.0, max_iter=500, random_state=42)
            clf.fit(sc.transform(X[tr]), y_all[tr])
            oof_p[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
            used[te] = True
        m = compute_link_metrics(y_all[used], oof_p[used], seed=42)
        return {"encoder": name, "n_evaluated": int(used.sum()), "n_genes": len(genes), **m}

    bench = {
        "grantham_only": _eval_gene_grouped(X_gr, "grantham_1974_baseline"),
        "kmer_4_dna_64d": _eval_gene_grouped(X_km, "asclepia_kmer4_64d_plus_grantham"),
        "nt_500m_human_ref": _eval_gene_grouped(X_nt, nt_id + "_plus_grantham"),
        "nt_500m_zero_shot_cos": {"encoder": nt_id + "_zero_shot_cosine", **compute_link_metrics(y_all, (nt_cos - nt_cos.min()) / (np.ptp(nt_cos) + 1e-8), seed=42)},
    }
    print("  Genome ClinVar LOGO-gene results:", json.dumps({k: {"roc_auc": v["roc_auc"], "pr_auc": v["pr_auc"], "ece": v["ece"]} for k, v in bench.items()}, indent=2), flush=True)

    artifact = {
        "benchmark_id": "genome_clinvar_wave2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_sha(),
        "note": "Clinical significance labels (ClinVar) are DISTINCT from biochemical functional impact.",
        "clinvar_review_status_audit": {
            "total_records": len(crev),
            "counts_by_status": dict(status_counts),
            "ge_1_star_no_conflict": len(star_ge1),
            "ge_2_star_no_conflict": len(star_ge2),
        },
        "mapped_cds_dataset": {
            "n_variants": len(rows),
            "n_pathogenic": int(sum(y_all)),
            "n_benign": int(len(y_all) - sum(y_all)),
            "genes": genes,
            "clinvar_expanded_sha256": file_checksum(RAW_DIR / "clinvar_expanded.json"),
            "ensembl_cds_sha256": file_checksum(RAW_DIR / "ensembl_human_cds.json"),
            "is_synthetic": False,
            "is_fixture": False,
        },
        "leave_one_gene_out_benchmarks": bench,
    }
    (MANIFEST_DIR / "genome_clinvar_wave2.json").write_text(json.dumps(artifact, indent=2), encoding="utf-8")

    md = [
        "# Wave 2 Genome & Evolution Benchmark Report (P4)",
        f"- **Generated:** {artifact['generated_at']}",
        f"- **Commit:** `{artifact['git_commit'][:7]}`",
        "- **Split:** Strict Leave-One-Gene-Out (LOGO) across exact Ensembl GRCh38 CDS transcripts (prevents same-gene/positional leakage).",
        "- **Important:** ClinVar pathogenicity is a clinical classification task, distinct from biochemical enzyme/stability impact.",
        "",
        "## ClinVar Review-Status Audit (`clinvar_reviewed.json`, n=600)",
        "| Review Status | Count |",
        "|---|---:|",
    ]
    for st, cnt in sorted(status_counts.items(), key=lambda kv: -kv[1]):
        md.append(f"| `{st}` | {cnt} |")
    md.extend([
        "",
        f"## Leave-One-Gene-Out ClinVar SNV Benchmark (n={len(rows)} variants, {len(genes)} genes)",
        "| Model / Encoder | ROC-AUC (95% CI) | PR-AUC | Brier | ECE |",
        "|---|---|---|---|---|",
    ])
    for k, v in bench.items():
        md.append(f"| `{k}` | {v['roc_auc']} ({v['roc_auc_ci95'][0]}–{v['roc_auc_ci95'][1]}) | {v['pr_auc']} | {v['brier_score']} | {v['ece']} |")
    (GEN_BENCH_DIR / "wave2_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return artifact


if __name__ == "__main__":
    run_p3_protein()
    run_p4_genome()
    print("\n[DONE] Wave 2 benchmarks complete.", flush=True)
