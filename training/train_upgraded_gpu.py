"""Upgraded GPU benchmark: ESM-2 650M + InductivePPIHead + NT-500M-human-ref + Human RECON1 (1,905 genes).

Runs 100% locally on RTX 5050 CUDA fp16 once models are cached.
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
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.registry.model_registry import ModelCard, ModelRegistry
from engines.cellular_engine.advanced import load_bigg_json_model
from engines.cellular_engine.metabolism import compare_knockout, solve_fba
from engines.protein_engine.ppi import build_ppi_graph, node_disjoint_edge_split
from models.protein.ppi_gnn import GATPPI, GraphSAGEPPI, InductivePPIHead
from training.trainers.lifecycle import expected_calibration_error, save_checkpoint, set_global_seed

RAW_DIR = ROOT / "data" / "raw" / "real_world"
CKPT_DIR = ROOT / "training" / "checkpoints"
OUT_JSON = ROOT / "experiments" / "results" / "upgraded_gpu_benchmark_v2.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _embed_esm2(model_id: str, seqs: list[str]) -> np.ndarray:
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    mdl = AutoModel.from_pretrained(model_id, local_files_only=True)
    if DEVICE.type == "cuda":
        mdl = mdl.half()
    mdl = mdl.to(DEVICE).eval()
    vecs = []
    with torch.no_grad():
        for s in seqs:
            t = tok(s, return_tensors="pt", truncation=True, max_length=1022)
            t = {k: v.to(DEVICE) for k, v in t.items()}
            h = mdl(**t).last_hidden_state.squeeze(0)[1:-1].float().mean(dim=0).cpu().numpy()
            h /= np.linalg.norm(h) + 1e-8
            vecs.append(h.astype(np.float32))
    del mdl
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return np.vstack(vecs)


def benchmark_esm2_650m_and_inductive_head() -> dict[str, Any]:
    print("[1/3] Extracting ESM-2 650M (1,280-d fp16 CUDA) embeddings & training PPI models...", flush=True)
    up = json.loads((RAW_DIR / "uniprot_human_expanded.json").read_text(encoding="utf-8"))["proteins"]
    st = json.loads((RAW_DIR / "string_human_expanded_700.json").read_text(encoding="utf-8"))["edges"]
    ids = [p["protein_id"] for p in up]
    seqs = [p["sequence"] for p in up]
    edges = [(e["source_uniprot"], e["target_uniprot"], float(e["combined_score"])) for e in st]

    t0 = time.perf_counter()
    embs = _embed_esm2("facebook/esm2_t33_650M_UR50D", seqs)
    embed_secs = round(time.perf_counter() - t0, 2)
    np.save(ROOT / "data" / "embeddings" / "esm2_t33_650M_1280d_250.npy", embs)
    print(f"      Embedded {len(seqs)} proteins -> {embs.shape} in {embed_secs}s", flush=True)

    data, _, _ = build_ppi_graph(ids, embs, edges)

    # Transductive 70/10/20 evaluation
    all_pos = sorted({(min(int(u), int(v)), max(int(u), int(v))) for u, v in data.edge_index.t().tolist() if int(u) != int(v)})
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(all_pos))
    n_te, n_va = len(all_pos) // 5, len(all_pos) // 10
    te_pos, va_pos, tr_pos = [all_pos[i] for i in perm[:n_te]], [all_pos[i] for i in perm[n_te : n_te + n_va]], [all_pos[i] for i in perm[n_te + n_va :]]
    pos_set = set(all_pos)
    neg_pool, seen_neg = [], set()
    while len(neg_pool) < len(all_pos):
        u, v = int(rng.integers(len(ids))), int(rng.integers(len(ids)))
        if u != v and (min(u, v), max(u, v)) not in pos_set and (min(u, v), max(u, v)) not in seen_neg:
            seen_neg.add((min(u, v), max(u, v)))
            neg_pool.append((min(u, v), max(u, v)))
    te_neg, va_neg, tr_neg = neg_pool[:n_te], neg_pool[n_te : n_te + n_va], neg_pool[n_te + n_va :]

    def _ei(es):
        return torch.tensor([[u for u, v in es], [v for u, v in es]], dtype=torch.long, device=DEVICE)

    x = data.x.to(DEVICE)
    mp = torch.tensor([[u for u, v in tr_pos] + [v for u, v in tr_pos], [v for u, v in tr_pos] + [u for u, v in tr_pos]], dtype=torch.long, device=DEVICE)
    tr_l, tr_y = _ei(tr_pos + tr_neg), torch.tensor([1.0] * len(tr_pos) + [0.0] * len(tr_neg), device=DEVICE)
    va_l, va_y = _ei(va_pos + va_neg), np.array([1] * len(va_pos) + [0] * len(va_neg))
    te_l, te_y = _ei(te_pos + te_neg), np.array([1] * len(te_pos) + [0] * len(te_neg))

    trans: dict[str, Any] = {}
    for name, cls in (("graphsage", GraphSAGEPPI), ("gat", GATPPI)):
        set_global_seed(42)
        m = cls(x.size(1), 128, dropout=0.25).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=0.004, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=220)
        fn = nn.BCEWithLogitsLoss()
        best_va, best_st = -1.0, None
        for ep in range(220):
            m.train()
            opt.zero_grad()
            fn(m(x, mp, tr_l), tr_y).backward()
            opt.step()
            sched.step()
            if (ep + 1) % 10 == 0:
                m.eval()
                with torch.no_grad():
                    vs = torch.sigmoid(m(x, mp, va_l)).cpu().numpy()
                    va = float(roc_auc_score(va_y, vs))
                    if va > best_va:
                        best_va, best_st = va, {k: v.cpu().clone() for k, v in m.state_dict().items()}
        if best_st:
            m.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
        m.eval()
        with torch.no_grad():
            ts = torch.sigmoid(m(x, mp, te_l)).cpu().numpy()
        save_checkpoint(m, CKPT_DIR / f"ppi_{name}_esm2_650m.pt", {"test_roc_auc": float(roc_auc_score(te_y, ts))})
        trans[name] = {
            "best_val_roc_auc": round(best_va, 4),
            "test_roc_auc": round(float(roc_auc_score(te_y, ts)), 4),
            "test_pr_auc": round(float(average_precision_score(te_y, ts)), 4),
            "test_brier": round(float(brier_score_loss(te_y, ts)), 4),
            "test_ece": expected_calibration_error(te_y, ts),
        }

    # Inductive 3-seed cold-start: compare GATPPI vs NEW cold-start-safe InductivePPIHead!
    ind_gat, ind_head, ind_cos = [], [], []
    for s in (42, 7, 123):
        set_global_seed(s)
        sp = node_disjoint_edge_split(data.x.size(0), data.edge_index, test_node_frac=0.25, seed=s)
        mp_s = sp["train_mp_edge_index"].to(DEVICE)
        tr_e, te_e = sp["train_pos"] + sp["train_neg"], sp["test_pos"] + sp["test_neg"]
        tl = _ei(tr_e)
        ty = torch.tensor([1.0] * len(sp["train_pos"]) + [0.0] * len(sp["train_neg"]), device=DEVICE)
        vl = _ei(te_e)
        vy = np.array([1] * len(sp["test_pos"]) + [0] * len(sp["test_neg"]))

        # Baseline cosine
        ind_cos.append(float(roc_auc_score(vy, [0.5 * (float(np.dot(embs[u], embs[v])) + 1.0) for u, v in te_e])))

        # Standard GATPPI
        mg = GATPPI(x.size(1), 64, dropout=0.3).to(DEVICE)
        og = torch.optim.AdamW(mg.parameters(), lr=0.003, weight_decay=2e-3)
        mg.train()
        for _ in range(120):
            og.zero_grad()
            nn.BCEWithLogitsLoss()(mg(x, mp_s, tl), ty).backward()
            og.step()
        mg.eval()
        with torch.no_grad():
            ind_gat.append(float(roc_auc_score(vy, torch.sigmoid(mg(x, mp_s, vl)).cpu().numpy())))

        # NEW InductivePPIHead (no zero-neighbor message-passing covariate shift!)
        mh = InductivePPIHead(x.size(1), 128, dropout=0.4).to(DEVICE)
        oh = torch.optim.AdamW(mh.parameters(), lr=0.002, weight_decay=1e-2)
        mh.train()
        for _ in range(140):
            oh.zero_grad()
            nn.BCEWithLogitsLoss()(mh(x, tl), ty).backward()
            oh.step()
        mh.eval()
        with torch.no_grad():
            sc_h = torch.sigmoid(mh(x, vl)).cpu().numpy()
        ind_head.append(float(roc_auc_score(vy, sc_h)))
        if s == 42:
            save_checkpoint(mh, CKPT_DIR / "ppi_inductive_head_esm2_650m.pt", {"seed42_inductive_roc_auc": ind_head[-1]})

    return {
        "encoder": "facebook/esm2_t33_650M_UR50D",
        "embedding_dim": int(embs.shape[1]),
        "embed_seconds": embed_secs,
        "transductive": trans,
        "inductive_node_disjoint_3seeds": {
            "cosine_baseline": {"roc_auc_mean": round(float(np.mean(ind_cos)), 4), "roc_auc_std": round(float(np.std(ind_cos)), 4)},
            "gat_gnn": {"roc_auc_mean": round(float(np.mean(ind_gat)), 4), "roc_auc_std": round(float(np.std(ind_gat)), 4)},
            "inductive_ppi_head": {"roc_auc_mean": round(float(np.mean(ind_head)), 4), "roc_auc_std": round(float(np.std(ind_head)), 4)},
        },
    }


def benchmark_nt_500m_human_dna() -> dict[str, Any]:
    print("[2/3] Testing native Nucleotide Transformer 500M Human Ref (CUDA fp16)...", flush=True)
    from transformers import AutoModel, AutoTokenizer

    nt_id = "InstaDeepAI/nucleotide-transformer-500m-human-ref"
    try:
        tok = AutoTokenizer.from_pretrained(nt_id, local_files_only=True)
        mdl = AutoModel.from_pretrained(nt_id, local_files_only=True)
        if DEVICE.type == "cuda":
            mdl = mdl.half()
        mdl = mdl.to(DEVICE).eval()
    except Exception as exc:
        return {"available": False, "error": str(exc)}

    txs = json.loads((RAW_DIR / "ensembl_human_cds.json").read_text(encoding="utf-8"))["transcripts"]
    def _emb(seq: str) -> np.ndarray:
        t = tok(seq[:600], return_tensors="pt", truncation=True, max_length=128)
        t = {k: v.to(DEVICE) for k, v in t.items()}
        with torch.no_grad():
            h = mdl(**t).last_hidden_state.squeeze(0).float().mean(dim=0).cpu().numpy()
        return h / (np.linalg.norm(h) + 1e-8)

    # Measure zero-shot DNA foundation model shift on canonical oncogenic vs synonymous mutations!
    hotspots = {
        "KRAS_G12D": ("KRAS", 35, "G", "A"),
        "KRAS_syn36": ("KRAS", 36, "T", "C"),  # GGT -> GGC (synonymous Gly12!)
        "TP53_R175H": ("TP53", 524, "G", "A"),
        "BRAF_V600E": ("BRAF", 1799, "T", "A"),
    }
    shifts: dict[str, Any] = {}
    for label, (gene, pos, ref, alt) in hotspots.items():
        if gene not in txs:
            continue
        cds = txs[gene]["cds"]
        if cds[pos - 1] != ref:
            continue
        start = max(0, pos - 180)
        end = min(len(cds), pos + 180)
        wt_win = cds[start:end]
        rel = pos - 1 - start
        alt_win = wt_win[:rel] + alt + wt_win[rel + 1 :]
        e_wt, e_alt = _emb(wt_win), _emb(alt_win)
        shifts[label] = {"cosine_distance": round(float(1.0 - np.dot(e_wt, e_alt)), 6), "window_bp": len(wt_win)}

    del mdl
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return {"available": True, "model_id": nt_id, "embedding_dim": int(len(e_wt)), "zero_shot_mutation_shifts": shifts}


def benchmark_recon1_fixed_genes() -> dict[str, Any]:
    print("[3/3] Verifying fixed human RECON1 loader (all 1,905 genes + ATP synthesis objective)...", flush=True)
    recon = load_bigg_json_model(RAW_DIR / "bigg_RECON1.json")
    n_genes = len(recon.genes)
    # Find ATP maintenance / ATP demand reaction to verify active metabolic flux!
    atp_rxn = next((r.reaction_id for r in recon.reactions if r.reaction_id in {"DM_atp_c_", "ATPM", "ATPS4m"}), recon.objective_reaction_id)
    sol = solve_fba(recon, objective_reaction_id=atp_rxn)
    # Test single-gene knockout of key human metabolic gene (e.g. first enzyme gene or HK1 Entrez 3098)
    ko_gene = "G_3098_AT1" if "G_3098_AT1" in recon.genes else recon.genes[0]
    ko = compare_knockout(recon, [ko_gene])
    return {
        "model_id": recon.model_id,
        "n_reactions": len(recon.reactions),
        "n_metabolites": len(recon.metabolites),
        "n_genes_parsed": n_genes,
        "objective_reaction": atp_rxn,
        "status": sol["status"],
        "optimal_flux": sol["objective_value"],
        "mass_balance_max_residual": sol["mass_balance_max_residual"],
        "sample_knockout": {"gene": ko_gene, "disabled_reactions": ko["disabled_reactions"][:5], "ko_status": ko["ko_status"]},
    }


def main() -> None:
    t0 = time.perf_counter()
    res = {
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
        "esm2_650m_protein": benchmark_esm2_650m_and_inductive_head(),
        "nucleotide_transformer_500m": benchmark_nt_500m_human_dna(),
        "recon1_fixed": benchmark_recon1_fixed_genes(),
    }
    res["total_seconds"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")

    mreg = ModelRegistry(ROOT / "data" / "registry" / "models.json")
    mreg.register(ModelCard(
        model_id="ppi_graphsage_esm2_650m",
        name="GraphSAGE PPI (ESM-2 650M, 1,280-d)",
        version="2.1.0",
        engine="protein_engine",
        category="task_specific",
        architecture="2-layer GraphSAGE (hidden=128) on ESM-2 650M embeddings",
        training_dataset_ids=["uniprot_human_expanded", "string_human_expanded_700"],
        split_strategy="transductive_70_10_20",
        metrics=res["esm2_650m_protein"]["transductive"]["graphsage"],
        checkpoint_path=str(CKPT_DIR / "ppi_graphsage_esm2_650m.pt"),
    ))
    mreg.register(ModelCard(
        model_id="ppi_inductive_head_esm2_650m",
        name="Inductive Cold-Start PPI Head (ESM-2 650M)",
        version="2.1.0",
        engine="protein_engine",
        category="task_specific",
        architecture="LayerNorm + Residual MLP + Cosine Skip",
        training_dataset_ids=["uniprot_human_expanded", "string_human_expanded_700"],
        split_strategy="strict_node_disjoint_3seeds",
        metrics=res["esm2_650m_protein"]["inductive_node_disjoint_3seeds"]["inductive_ppi_head"],
        checkpoint_path=str(CKPT_DIR / "ppi_inductive_head_esm2_650m.pt"),
    ))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
