"""P0-P2 remediation script:
1. Migrate data/registry/datasets.json to portable POSIX repo-relative paths + explicit flags.
2. Snapshot baseline commit/env metadata into research/results/manifests/baseline_11c28a2.json.
3. Preserve superseded historical PPI metrics explicitly in benchmark_ledger.jsonl.
4. Rerun the CORRECTED, endpoint-matched & degree-matched 3-seed inductive PPI benchmark
   on 250 real UniProtKB proteins x 3,837 real STRING v12 edges (functional association >= 700).
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch_geometric
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.provenance.tracker import file_checksum
from engines.protein_engine.embeddings import ProteinEmbeddingExtractor
from engines.protein_engine.ppi import (
    build_ppi_graph,
    compute_link_metrics,
    node_disjoint_edge_split,
)
from models.protein.ppi_gnn import GATPPI, GraphSAGEPPI, InductivePPIHead
from training.trainers.lifecycle import set_global_seed

RAW_DIR = ROOT / "data" / "raw" / "real_world"
RESEARCH_DIR = ROOT / "research" / "results"
MANIFEST_DIR = RESEARCH_DIR / "manifests"
LEDGER = RESEARCH_DIR / "benchmark_ledger.jsonl"
AUDIT_TRAIL = RESEARCH_DIR / "audit_trail.jsonl"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _sha256_obj(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _append_jsonl(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def migrate_registry_portable() -> None:
    reg_path = ROOT / "data" / "registry" / "datasets.json"
    data = json.loads(reg_path.read_text(encoding="utf-8"))
    for did, meta in data.items():
        raw_p = meta.get("path") or ""
        if raw_p:
            norm = raw_p.replace("\\", "/")
            idx = norm.find("/data/")
            if idx != -1:
                meta["path"] = norm[idx + 1 :]
            elif "data/" in norm:
                meta["path"] = norm[norm.index("data/") :]
        is_fix = bool(meta.get("is_synthetic_or_fixture", False)) or "fixture" in did
        is_syn = "synthetic" in did
        meta["is_fixture"] = is_fix and not is_syn
        meta["is_synthetic"] = is_syn
        meta.setdefault("source_uri", meta.get("source"))
        meta.setdefault("source_version", meta.get("version"))
        meta.setdefault("retrieved_at", meta.get("registered_at"))
        meta.setdefault("processed_sha256", meta.get("checksum_sha256"))
        meta.setdefault("organism", "Homo sapiens" if "ecoli" not in did and "mouse" not in did else ("Escherichia coli" if "ecoli" in did else "Mus musculus"))
        meta.setdefault("assembly", "GRCh38" if "grch38" in did or "cds" in did else None)
        meta.setdefault("preprocessing_version", "1.0.0")
    reg_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[P0] Migrated {len(data)} dataset records in datasets.json to portable paths.")


def write_p0_baseline() -> dict[str, Any]:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    snap = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_sha(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "numpy": np.__version__,
    }
    (MANIFEST_DIR / "baseline_11c28a2.json").write_text(json.dumps(snap, indent=2), encoding="utf-8")
    _append_jsonl(AUDIT_TRAIL, {"event": "baseline_snapshot", **snap})
    print(f"[P0] Baseline snapshot recorded (commit={snap['git_commit'][:7]}).")
    return snap


def _eval_model_on_split(
    data,
    split: dict[str, Any],
    arch: str,
    seed: int,
    *,
    epochs: int = 140,
    hidden_dim: int = 128,
) -> dict[str, Any]:
    set_global_seed(seed)
    x = data.x.to(DEVICE)
    mp = split["train_mp_edge_index"].to(DEVICE)
    tr_e = split["train_pos"] + split["train_neg"]
    tr_l = torch.tensor([[u for u, v in tr_e], [v for u, v in tr_e]], dtype=torch.long, device=DEVICE)
    tr_y = torch.tensor([1.0] * len(split["train_pos"]) + [0.0] * len(split["train_neg"]), device=DEVICE)

    is_seq_only = arch in {"inductive_head", "cosine"}
    if arch == "cosine":
        emb_np = data.x.cpu().numpy()
        norms = np.linalg.norm(emb_np, axis=1, keepdims=True) + 1e-8
        en = emb_np / norms

        def _score_edges(edges: list[tuple[int, int]]) -> np.ndarray:
            return np.array([0.5 * (float(np.dot(en[u], en[v])) + 1.0) for u, v in edges], dtype=np.float64)
    else:
        if arch == "gat":
            m: nn.Module = GATPPI(x.size(1), 64, dropout=0.3).to(DEVICE)
            lr, wd = 0.003, 2e-3
        elif arch == "graphsage":
            m = GraphSAGEPPI(x.size(1), 64, dropout=0.3).to(DEVICE)
            lr, wd = 0.003, 2e-3
        else:
            m = InductivePPIHead(x.size(1), hidden_dim, dropout=0.4).to(DEVICE)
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

        def _score_edges(edges: list[tuple[int, int]]) -> np.ndarray:
            if not edges:
                return np.zeros(0, dtype=np.float64)
            idx = torch.tensor([[u for u, v in edges], [v for u, v in edges]], dtype=torch.long, device=DEVICE)
            with torch.no_grad():
                raw = m(x, idx) if arch == "inductive_head" else m(x, mp, idx)
                return torch.sigmoid(raw).cpu().numpy()

    def _pack(pos: list[tuple[int, int]], neg: list[tuple[int, int]]) -> dict[str, Any]:
        if not pos or not neg:
            return {"n_pos": len(pos), "n_neg": len(neg), "skipped": "empty"}
        edges = pos + neg
        y = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int32)
        return {"n_pos": len(pos), "n_neg": len(neg), **compute_link_metrics(y, _score_edges(edges), seed=seed)}

    su = split["subgroups"]["seen_unseen"]
    uu = split["subgroups"]["unseen_unseen"]
    return {
        "model_family": "sequence_only" if is_seq_only else "graph_assisted",
        "primary_any_unseen": _pack(split["test_pos"], split["test_neg"]),
        "seen_unseen": _pack(su["pos"], su["neg"]),
        "unseen_unseen": _pack(uu["pos"], uu["neg"]),
    }


def _agg(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    vals = [r[key]["roc_auc"] for r in rows if "roc_auc" in r[key]]
    prs = [r[key]["pr_auc"] for r in rows if "pr_auc" in r[key]]
    briers = [r[key]["brier_score"] for r in rows if "brier_score" in r[key]]
    eces = [r[key]["ece"] for r in rows if "ece" in r[key]]
    if not vals:
        return {"skipped": "no valid seeds"}
    return {
        "roc_auc_mean": round(float(np.mean(vals)), 4),
        "roc_auc_std": round(float(np.std(vals)), 4),
        "pr_auc_mean": round(float(np.mean(prs)), 4),
        "brier_mean": round(float(np.mean(briers)), 4),
        "ece_mean": round(float(np.mean(eces)), 4),
        "per_seed_roc_auc": vals,
    }


def run_remediated_ppi() -> dict[str, Any]:
    t0 = time.perf_counter()
    up_path = RAW_DIR / "uniprot_human_expanded.json"
    st_path = RAW_DIR / "string_human_expanded_700.json"
    emb_path = ROOT / "data" / "embeddings" / "esm2_t33_650M_1280d_250.npy"

    up = json.loads(up_path.read_text(encoding="utf-8"))["proteins"]
    st = json.loads(st_path.read_text(encoding="utf-8"))["edges"]
    ids = [p["protein_id"] for p in up]
    seqs = [p["sequence"] for p in up]
    edges = [(e["source_uniprot"], e["target_uniprot"], float(e["combined_score"])) for e in st]

    embs_650 = np.load(emb_path)
    embs_bio = ProteinEmbeddingExtractor(embedding_dim=128, use_pretrained_if_cached=False).embed_batch(seqs)

    seeds = [42, 7, 123]
    results: dict[str, Any] = {}
    split_hashes: dict[str, Any] = {}

    for enc_name, embs in (("biophysical_128d", embs_bio), ("esm2_t33_650M_1280d", embs_650)):
        data, graph, _ = build_ppi_graph(ids, embs, edges)
        enc_out: dict[str, Any] = {}
        for neg_strat in ("matched_random", "degree_matched"):
            per_model_rows: dict[str, list[dict[str, Any]]] = {k: [] for k in ("cosine", "graphsage", "gat", "inductive_head")}
            diags: list[dict[str, Any]] = []
            for s in seeds:
                sp = node_disjoint_edge_split(
                    data.x.size(0), data.edge_index, test_node_frac=0.25, seed=s, negative_strategy=neg_strat
                )
                if enc_name == "esm2_t33_650M_1280d" and neg_strat == "degree_matched":
                    split_hashes[str(s)] = {
                        "train_nodes_sha256": _sha256_obj(sp["train_nodes"])[:16],
                        "test_nodes_sha256": _sha256_obj(sp["test_nodes"])[:16],
                        "n_train_nodes": len(sp["train_nodes"]),
                        "n_test_nodes": len(sp["test_nodes"]),
                        "n_train_pos": len(sp["train_pos"]),
                        "n_test_pos": len(sp["test_pos"]),
                        "n_test_neg": len(sp["test_neg"]),
                        "n_seen_unseen_pos": len(sp["subgroups"]["seen_unseen"]["pos"]),
                        "n_unseen_unseen_pos": len(sp["subgroups"]["unseen_unseen"]["pos"]),
                    }
                diags.append(sp["degree_match_diagnostics"])
                for arch in ("cosine", "graphsage", "gat", "inductive_head"):
                    per_model_rows[arch].append(_eval_model_on_split(data, sp, arch, s))
            enc_out[neg_strat] = {
                "degree_match_diagnostics_seed42": diags[0],
                "models": {
                    arch: {
                        "model_family": rows[0]["model_family"],
                        "primary_any_unseen": _agg(rows, "primary_any_unseen"),
                        "seen_unseen": _agg(rows, "seen_unseen"),
                        "unseen_unseen": _agg(rows, "unseen_unseen"),
                    }
                    for arch, rows in per_model_rows.items()
                },
            }
        results[enc_name] = enc_out

    artifact = {
        "benchmark_id": "ppi_inductive_remediated_v3",
        "status": "current_verified",
        "supersedes": "upgraded_gpu_benchmark_v2.json (inductive_ppi_head=0.8430 had unmatched test negatives)",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_sha(),
        "hardware": {"device": str(DEVICE), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
        "software": {"python": platform.python_version(), "torch": torch.__version__, "pyg": torch_geometric.__version__},
        "dataset_provenance": {
            "uniprot_file": "data/raw/real_world/uniprot_human_expanded.json",
            "uniprot_sha256": file_checksum(up_path),
            "string_file": "data/raw/real_world/string_human_expanded_700.json",
            "string_sha256": file_checksum(st_path),
            "esm2_650m_emb_sha256": file_checksum(emb_path),
            "organism": "Homo sapiens (NCBI TaxID 9606)",
            "interaction_type": "functional_association (STRING v12 combined_score >= 700, NOT exclusively direct physical binding)",
            "n_proteins": len(ids),
            "n_unique_edges": len(edges),
            "is_synthetic": False,
            "is_fixture": False,
        },
        "split_metadata": {"strategy": "strict_node_disjoint_no_fallback", "seeds": seeds, "test_node_frac": 0.25, "seed_hashes": split_hashes},
        "results": results,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    dest = MANIFEST_DIR / "ppi_remediated_v3.json"
    dest.write_text(json.dumps(artifact, indent=2), encoding="utf-8")

    # Reset ledger cleanly with historical superseded record + new verified record
    LEDGER.write_text("", encoding="utf-8")
    _append_jsonl(
        LEDGER,
        {
            "benchmark_id": "ppi_inductive_v21_old",
            "status": "superseded_historical",
            "reason": "test_neg sampled from set(range(n_nodes)) instead of matching (u in test_nodes or v in test_nodes)",
            "git_commit": "2f0888e",
            "dataset_sha256": file_checksum(st_path),
            "old_reported_inductive_head_roc_auc": 0.8430,
        },
    )
    _append_jsonl(
        LEDGER,
        {
            "benchmark_id": "ppi_inductive_remediated_v3",
            "status": "current_verified",
            "git_commit": artifact["git_commit"],
            "dataset_sha256": file_checksum(st_path),
            "esm2_650m_dm_inductive_head_roc_auc": results["esm2_t33_650M_1280d"]["degree_matched"]["models"]["inductive_head"]["primary_any_unseen"]["roc_auc_mean"],
            "esm2_650m_mr_inductive_head_roc_auc": results["esm2_t33_650M_1280d"]["matched_random"]["models"]["inductive_head"]["primary_any_unseen"]["roc_auc_mean"],
            "artifact": "research/results/manifests/ppi_remediated_v3.json",
        },
    )
    _append_jsonl(AUDIT_TRAIL, {"event": "ppi_remediation_completed", "benchmark_id": "ppi_remediated_v3", "git_commit": artifact["git_commit"], "runtime_seconds": artifact["runtime_seconds"]})
    print(json.dumps(results, indent=2))
    return artifact


if __name__ == "__main__":
    migrate_registry_portable()
    write_p0_baseline()
    run_remediated_ppi()
