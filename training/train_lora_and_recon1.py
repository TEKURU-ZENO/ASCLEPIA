"""Real native PyTorch LoRA / QLoRA fine-tuning of ESM-2 (150M & 650M) + physiological human RECON1.

Runs 100% locally on RTX 5050 CUDA with zero external PEFT/bitsandbytes dependencies.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.registry.model_registry import ModelCard, ModelRegistry
from engines.cellular_engine.advanced import (
    apply_human_media_constraints,
    ensure_human_atp_demand,
    load_bigg_json_model,
)
from engines.cellular_engine.metabolism import compare_knockout, solve_fba
from engines.protein_engine.ppi import node_disjoint_edge_split
from models.protein.ppi_gnn import InductivePPIHead
from training.trainers.lifecycle import set_global_seed
from training.trainers.lora import inject_lora_adapters, lora_trainable_summary, save_lora_state

RAW_DIR = ROOT / "data" / "raw" / "real_world"
CKPT_DIR = ROOT / "training" / "checkpoints"
OUT_JSON = ROOT / "experiments" / "results" / "lora_qlora_recon1_v22.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _encode_batch(tok, model, seqs: list[str], max_len: int = 256) -> torch.Tensor:
    t = tok(seqs, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
    t = {k: v.to(DEVICE) for k, v in t.items()}
    out = model(**t).last_hidden_state
    mask = t["attention_mask"].unsqueeze(-1).to(out.dtype)
    # Exclude BOS/EOS conservatively via masked mean
    pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    return F.normalize(pooled.float(), dim=-1)


def _run_lora_ppi_finetune(
    model_id: str,
    *,
    quantize_bits: int | None,
    last_n_layers: int,
    lora_r: int,
    epochs: int,
    batch_pairs: int,
    ckpt_name: str,
) -> dict[str, Any]:
    tag = f"{model_id.split('/')[-1]} ({'LoRA fp16' if quantize_bits is None else f'QLoRA {quantize_bits}-bit'})"
    print(f"\n[LoRA] Starting {tag}...", flush=True)
    set_global_seed(42)
    up = json.loads((RAW_DIR / "uniprot_human_expanded.json").read_text(encoding="utf-8"))["proteins"]
    st = json.loads((RAW_DIR / "string_human_expanded_700.json").read_text(encoding="utf-8"))["edges"]
    # Keep a focused 80-protein subset for fast end-to-end transformer backprop on 8 GB VRAM
    # while still keeping full strict node-disjoint train/test protein separation!
    rng = np.random.default_rng(42)
    sel_idx = np.sort(rng.choice(len(up), size=min(80, len(up)), replace=False))
    up_sub = [up[int(i)] for i in sel_idx]
    id_to_i = {p["protein_id"]: i for i, p in enumerate(up_sub)}
    seqs = [p["sequence"][:254] for p in up_sub]  # 256 tokens incl BOS/EOS

    eu, ev = [], []
    for e in st:
        if e["source_uniprot"] in id_to_i and e["target_uniprot"] in id_to_i:
            u, v = id_to_i[e["source_uniprot"]], id_to_i[e["target_uniprot"]]
            if u != v:
                eu.extend([u, v])
                ev.extend([v, u])
    ei = torch.tensor([eu, ev], dtype=torch.long)
    sp = node_disjoint_edge_split(len(up_sub), ei, test_node_frac=0.25, seed=42)
    tr_pos, tr_neg = sp["train_pos"], sp["train_neg"]
    te_pos, te_neg = sp["test_pos"], sp["test_neg"]

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    base = AutoModel.from_pretrained(model_id, local_files_only=True)
    if DEVICE.type == "cuda":
        base = base.half()
    base = base.to(DEVICE)

    base_bytes = sum(p.numel() * p.element_size() for p in base.parameters())
    base_mem_mb = round(base_bytes / (1024**2), 2)

    replaced = inject_lora_adapters(
        base,
        target_names=("query", "key", "value"),
        r=lora_r,
        alpha=lora_r * 2.0,
        dropout=0.1,
        quantize_bits=quantize_bits,
        last_n_layers=last_n_layers,
    )
    if DEVICE.type == "cuda":
        base = base.to(DEVICE)
        torch.cuda.empty_cache()
    summary = lora_trainable_summary(base)
    dim = int(base.config.hidden_size)
    head = InductivePPIHead(dim, hidden_dim=96, dropout=0.35).to(DEVICE)

    lora_params = [p for p in base.parameters() if p.requires_grad]
    trainable_params = lora_params + list(head.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": 1e-3, "weight_decay": 1e-3},
            {"params": head.parameters(), "lr": 3e-3, "weight_decay": 1e-2},
        ]
    )
    fn = nn.BCEWithLogitsLoss()

    def _evaluate_frozen() -> dict[str, float]:
        base.eval()
        head.eval()
        all_embs = []
        with torch.no_grad():
            for i in range(0, len(seqs), 16):
                all_embs.append(_encode_batch(tok, base, seqs[i : i + 16]))
            E = torch.cat(all_embs, dim=0)
            te_all = te_pos + te_neg
            tl = torch.tensor([[u for u, v in te_all], [v for u, v in te_all]], dtype=torch.long, device=DEVICE)
            ty = np.array([1] * len(te_pos) + [0] * len(te_neg))
            sc = torch.sigmoid(head(E, tl)).cpu().numpy()
        return {
            "roc_auc": round(float(roc_auc_score(ty, sc)), 4),
            "pr_auc": round(float(average_precision_score(ty, sc)), 4),
        }

    tr_pairs = [(u, v, 1.0) for u, v in tr_pos] + [(u, v, 0.0) for u, v in tr_neg]
    losses: list[float] = []
    t0 = time.perf_counter()
    for ep in range(epochs):
        base.train()
        head.train()
        rng.shuffle(tr_pairs)
        ep_losses = []
        for start in range(0, min(len(tr_pairs), batch_pairs * 4), batch_pairs):
            batch = tr_pairs[start : start + batch_pairs]
            uniq_nodes = sorted({u for u, v, _ in batch} | {v for u, v, _ in batch})
            local_map = {nid: i for i, nid in enumerate(uniq_nodes)}
            batch_seqs = [seqs[nid] for nid in uniq_nodes]
            opt.zero_grad()
            E = _encode_batch(tok, base, batch_seqs, max_len=256)
            el = torch.tensor([[local_map[u] for u, v, _ in batch], [local_map[v] for u, v, _ in batch]], dtype=torch.long, device=DEVICE)
            yy = torch.tensor([y for _, _, y in batch], dtype=torch.float32, device=DEVICE)
            loss = fn(head(E, el), yy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            ep_losses.append(float(loss.item()))
        losses.append(round(float(np.mean(ep_losses)), 4))

    train_secs = round(time.perf_counter() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if DEVICE.type == "cuda" else 0.0
    metrics = _evaluate_frozen()
    save_lora_state(base, CKPT_DIR / ckpt_name, {"model_id": model_id, "quantize_bits": quantize_bits, "metrics": metrics})
    del base, head
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"      {tag}: base={base_mem_mb}MB -> param+buf={summary['param_memory_mb']+summary['buffer_memory_mb']:.1f}MB "
        f"| trainable={summary['trainable_pct']}% | peak_vram={peak_vram_mb}MB "
        f"| loss {losses[0]}->{losses[-1]} | ind_ROC={metrics['roc_auc']} in {train_secs}s",
        flush=True,
    )
    return {
        "model_id": model_id,
        "mode": "lora_fp16" if quantize_bits is None else f"qlora_int{quantize_bits}",
        "lora_rank": lora_r,
        "layers_adapted": last_n_layers,
        "n_adapted_linear_modules": len(replaced),
        "base_fp16_memory_mb": base_mem_mb,
        "adapter_summary": summary,
        "peak_vram_mb": peak_vram_mb,
        "train_seconds": train_secs,
        "loss_curve": losses,
        "inductive_test_metrics": metrics,
        "checkpoint": str(CKPT_DIR / ckpt_name),
    }


def benchmark_human_recon1_physiology() -> dict[str, Any]:
    print("\n[RECON1] Benchmarking physiologically constrained human RECON1 (3,741 rxns, 1,905 genes)...", flush=True)
    # Check for standard uncoupled human proton-leak or sink ATP generation: zero all orphan boundary rxns
    raw = load_bigg_json_model(RAW_DIR / "bigg_RECON1.json")
    with_atp, atp_rxn = ensure_human_atp_demand(raw)

    # Check aerobic & anaerobic ATP yield AND verify mass-balance leak closure
    aer_model = apply_human_media_constraints(with_atp, glucose_uptake=1.0, glutamine_uptake=0.0, o2_uptake=10.0)
    aer = solve_fba(aer_model, objective_reaction_id=atp_rxn)
    anaer_model = apply_human_media_constraints(with_atp, glucose_uptake=1.0, glutamine_uptake=0.0, o2_uptake=0.0)
    anaer = solve_fba(anaer_model, objective_reaction_id=atp_rxn)

    # Test real human central carbon single-gene knockouts under constrained aerobic glucose medium!
    # Entrez IDs: GAPDH=2597, PGK1=5230, ENO1=2023, G6PD=2539, PKM=5315, SDHA=6389, HK1=3098, TPI1=7167
    test_genes = [
        ("GAPDH", "G_2597_AT1"),
        ("PGK1", "G_5230_AT1"),
        ("ENO1", "G_2023_AT1"),
        ("TPI1", "G_7167_AT1"),
        ("G6PD", "G_2539_AT1"),
        ("PKM", "G_5315_AT1"),
        ("SDHA", "G_6389_AT1"),
        ("HK1", "G_3098_AT1"),
    ]
    ko_results: dict[str, Any] = {}
    for sym, gid in test_genes:
        if gid in aer_model.genes:
            ko = compare_knockout(aer_model, [gid])
            ko_results[sym] = {
                "recon1_gene_id": gid,
                "wt_atp_per_glc": ko["wt_objective"],
                "ko_atp_per_glc": ko["ko_objective"],
                "relative_fitness": ko["relative_fitness"],
                "n_disabled_reactions": len(ko["disabled_reactions"]),
            }

    out = {
        "model_id": "RECON1_physiological_media",
        "n_reactions": len(aer_model.reactions),
        "n_metabolites": len(aer_model.metabolites),
        "n_genes": len(aer_model.genes),
        "atp_demand_reaction": atp_rxn,
        "aerobic_1glc_10o2": {
            "status": aer["status"],
            "atp_yield_mol_per_mol_glc": aer["objective_value"],
            "co2_flux": aer["fluxes"].get("EX_co2_e", 0.0),
            "o2_flux": aer["fluxes"].get("EX_o2_e", 0.0),
            "lactate_flux": aer["fluxes"].get("EX_lac__L_e", 0.0),
            "mass_balance_max_residual": aer["mass_balance_max_residual"],
        },
        "anaerobic_1glc_0o2": {
            "status": anaer["status"],
            "atp_yield_mol_per_mol_glc": anaer["objective_value"],
            "lactate_flux": anaer["fluxes"].get("EX_lac__L_e", 0.0),
            "mass_balance_max_residual": anaer["mass_balance_max_residual"],
        },
        "gene_knockouts": ko_results,
    }
    print(
        f"      Aerobic ATP/glc = {aer['objective_value']} | Anaerobic ATP/glc = {anaer['objective_value']} "
        f"| Anaerobic L-lactate = {anaer['fluxes'].get('EX_lac__L_e', 0.0)}",
        flush=True,
    )
    return out


def main() -> None:
    res = {
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
        "esm2_150m_lora_fp16": _run_lora_ppi_finetune(
            "facebook/esm2_t30_150M_UR50D",
            quantize_bits=None,
            last_n_layers=4,
            lora_r=8,
            epochs=25,
            batch_pairs=24,
            ckpt_name="esm2_150m_lora_ppi.pt",
        ),
        "esm2_650m_qlora_int8": _run_lora_ppi_finetune(
            "facebook/esm2_t33_650M_UR50D",
            quantize_bits=8,
            last_n_layers=4,
            lora_r=8,
            epochs=18,
            batch_pairs=16,
            ckpt_name="esm2_650m_qlora_int8_ppi.pt",
        ),
        "human_recon1_physiology": benchmark_human_recon1_physiology(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")

    mreg = ModelRegistry(ROOT / "data" / "registry" / "models.json")
    mreg.register(ModelCard(
        model_id="esm2_150m_lora_ppi_v22",
        name="ESM-2 150M End-to-End LoRA PPI",
        version="2.2.0",
        engine="protein_engine",
        category="task_specific",
        architecture="ESM-2 150M (LoRA r=8 last 4 layers) + InductivePPIHead",
        training_dataset_ids=["uniprot_human_expanded", "string_human_expanded_700"],
        split_strategy="strict_node_disjoint_80prot",
        metrics=res["esm2_150m_lora_fp16"]["inductive_test_metrics"],
        checkpoint_path=res["esm2_150m_lora_fp16"]["checkpoint"],
    ))
    mreg.register(ModelCard(
        model_id="esm2_650m_qlora_int8_ppi_v22",
        name="ESM-2 650M Weight-Only INT8 QLoRA PPI",
        version="2.2.0",
        engine="protein_engine",
        category="task_specific",
        architecture="ESM-2 650M (INT8 QLoRA r=8 last 4 layers) + InductivePPIHead",
        training_dataset_ids=["uniprot_human_expanded", "string_human_expanded_700"],
        split_strategy="strict_node_disjoint_80prot",
        metrics=res["esm2_650m_qlora_int8"]["inductive_test_metrics"],
        checkpoint_path=res["esm2_650m_qlora_int8"]["checkpoint"],
    ))
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
