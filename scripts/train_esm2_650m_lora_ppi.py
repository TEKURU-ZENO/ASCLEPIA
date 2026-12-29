"""Track 3 (v3.8.0): Local release_clean ESM-2 650M fp16 End-to-End LoRA PPI Trainer.

Reproduces the Colab T4 600-step, 8-bin degree-matched, unseen-unseen node-disjoint protocol
from a single committed script with exact checkpoint SHA-256 and git_dirty=false enforcement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.experiment.schema import capture_git_provenance, sha256_file
from training.trainers.lifecycle import set_global_seed

os.environ.setdefault("HF_HUB_OFFLINE", "1")
RAW = ROOT / "data" / "raw" / "real_world"
CKPT_DIR = ROOT / "training" / "checkpoints"
MANIFEST_DIR = ROOT / "research" / "results" / "manifests"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)


class LoRALinear(nn.Module):
    """Minimal rank-r LoRA adapter wrapping a frozen Linear layer (no peft dependency needed)."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / r
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.randn(r, base.in_features, device=dev, dtype=torch.float32) * 0.01)
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = (x.float() @ self.lora_a.t() @ self.lora_b.t()) * self.scale
        return base_out + delta.to(base_out.dtype)


def inject_lora(model: nn.Module, *, n_last_layers: int = 4, r: int = 8, alpha: float = 16.0) -> list[str]:
    replaced: list[str] = []
    layers = model.encoder.layer[-n_last_layers:]
    for i, layer in enumerate(layers):
        attn = layer.attention.self
        for attr in ("query", "value"):
            orig = getattr(attn, attr)
            if isinstance(orig, nn.Linear):
                setattr(attn, attr, LoRALinear(orig, r=r, alpha=alpha))
                replaced.append(f"layer[-{n_last_layers - i}].{attr}")
    return replaced


def degree_matched_8bin_negatives(
    pos_pairs: np.ndarray,
    allowed_nodes: np.ndarray,
    node_deg: np.ndarray,
    forbidden: set[tuple[int, int]],
    seed: int,
) -> tuple[np.ndarray, int]:
    """Sample 1:1 negatives matching exact 8-quantile-bin endpoint degree profile."""
    rng = np.random.default_rng(seed)
    degs = node_deg[allowed_nodes]
    qs = np.unique(np.quantile(degs, np.linspace(0.0, 1.0, 9)))
    if len(qs) < 2:
        qs = np.array([degs.min() - 1, degs.max() + 1])

    def _bin(v: int) -> int:
        return int(np.clip(np.searchsorted(qs, node_deg[v], side="right") - 1, 0, len(qs) - 2))

    by_bin: dict[int, list[int]] = {}
    for n in allowed_nodes:
        by_bin.setdefault(_bin(int(n)), []).append(int(n))
    for k in by_bin:
        by_bin[k] = list(by_bin[k])

    negs: list[tuple[int, int]] = []
    used: set[tuple[int, int]] = set()
    fallbacks = 0
    for u, v in pos_pairs:
        bu, bv = _bin(int(u)), _bin(int(v))
        pool_u = by_bin.get(bu) or allowed_nodes.tolist()
        pool_v = by_bin.get(bv) or allowed_nodes.tolist()
        found = None
        for _ in range(40):
            a = int(pool_u[rng.integers(0, len(pool_u))])
            b = int(pool_v[rng.integers(0, len(pool_v))])
            if a == b:
                continue
            pr = (min(a, b), max(a, b))
            if pr not in forbidden and pr not in used:
                found = pr
                break
        if found is None:
            fallbacks += 1
            for _ in range(100):
                a = int(allowed_nodes[rng.integers(0, len(allowed_nodes))])
                b = int(allowed_nodes[rng.integers(0, len(allowed_nodes))])
                if a == b:
                    continue
                pr = (min(a, b), max(a, b))
                if pr not in forbidden and pr not in used:
                    found = pr
                    break
        if found is not None:
            used.add(found)
            negs.append(found)
    return np.asarray(negs, dtype=np.int64), fallbacks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-pairs", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    prov = capture_git_provenance(ROOT, script_path=__file__, require_clean=not args.allow_dirty)
    set_global_seed(args.seed)
    t0 = time.perf_counter()

    up = json.loads((RAW / "uniprot_human_ppi2.json").read_text(encoding="utf-8"))["proteins"]
    st = json.loads((RAW / "string_human_ppi2_700.json").read_text(encoding="utf-8"))["edges"]
    id2i = {p["protein_id"]: i for i, p in enumerate(up)}
    seqs = [p["sequence"][: args.max_len] for p in up]
    n_nodes = len(up)
    pairs = np.asarray(
        [(min(id2i[e["source_uniprot"]], id2i[e["target_uniprot"]]), max(id2i[e["source_uniprot"]], id2i[e["target_uniprot"]]))
         for e in st if e["source_uniprot"] in id2i and e["target_uniprot"] in id2i and e["source_uniprot"] != e["target_uniprot"]],
        dtype=np.int64,
    )
    pairs = np.unique(pairs, axis=0)
    pos_set = {(int(a), int(b)) for a, b in pairs}

    # Strict unseen-unseen node-disjoint split (20% held-out nodes; test positives have BOTH endpoints held out!)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_nodes)
    n_te = int(0.2 * n_nodes)
    te_nodes = set(perm[:n_te].tolist())
    tr_nodes = set(perm[n_te:].tolist())
    tr_pos = np.asarray([e for e in pairs if int(e[0]) in tr_nodes and int(e[1]) in tr_nodes], dtype=np.int64)
    te_pos = np.asarray([e for e in pairs if int(e[0]) in te_nodes and int(e[1]) in te_nodes], dtype=np.int64)

    deg = np.zeros(n_nodes, dtype=np.int32)
    for a, b in pairs:
        deg[a] += 1
        deg[b] += 1

    tr_neg, tr_fb = degree_matched_8bin_negatives(tr_pos, np.array(sorted(tr_nodes)), deg, pos_set, args.seed)
    te_neg, te_fb = degree_matched_8bin_negatives(te_pos, np.array(sorted(te_nodes)), deg, pos_set, args.seed + 1)

    tr_pairs = np.vstack([tr_pos, tr_neg])
    tr_y = np.asarray([1.0] * len(tr_pos) + [0.0] * len(tr_neg), dtype=np.float32)
    te_pairs = np.vstack([te_pos, te_neg])
    te_y = np.asarray([1] * len(te_pos) + [0] * len(te_neg), dtype=np.int32)

    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = "facebook/esm2_t33_650M_UR50D"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    esm = AutoModel.from_pretrained(model_id, local_files_only=True, dtype=torch.float16)
    for p in esm.parameters():
        p.requires_grad = False
    if hasattr(esm, "gradient_checkpointing_enable"):
        esm.gradient_checkpointing_enable()
    lora_names = inject_lora(esm, n_last_layers=4, r=8, alpha=16.0)
    esm.to(device)

    hidden = esm.config.hidden_size
    head = nn.Sequential(
        nn.LayerNorm(hidden * 2),
        nn.Linear(hidden * 2, 256),
        nn.GELU(),
        nn.Dropout(0.25),
        nn.Linear(256, 1),
    ).to(device)

    trainable = [p for p in esm.parameters() if p.requires_grad] + list(head.parameters())
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in esm.parameters()) + sum(p.numel() for p in head.parameters())
    opt = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=1e-2)
    bce = nn.BCEWithLogitsLoss()

    def _encode(batch_seqs: list[str]) -> torch.Tensor:
        enc = tok(batch_seqs, padding=True, truncation=True, max_length=args.max_len + 2, return_tensors="pt").to(device)
        out = esm(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).to(out.dtype)
        return ((out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)).float()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print(f"Training ESM-2 650M fp16 LoRA ({len(lora_names)} layers, {n_trainable:,}/{n_total:,} trainable, {args.steps} steps, max_len={args.max_len})", flush=True)
    losses = []
    esm.train()
    head.train()
    for step in range(1, args.steps + 1):
        b_idx = rng.integers(0, len(tr_pairs), size=args.batch_pairs)
        pb = tr_pairs[b_idx]
        yb = torch.tensor(tr_y[b_idx], dtype=torch.float32, device=device)
        # Deduplicate sequences inside micro-batch to cut forward compute nearly in half!
        uniq_nodes = sorted({int(x) for row in pb for x in row})
        umap = {nid: j for j, nid in enumerate(uniq_nodes)}
        z = _encode([seqs[nid] for nid in uniq_nodes])
        za = z[[umap[int(a)] for a in pb[:, 0]]]
        zb = z[[umap[int(b)] for b in pb[:, 1]]]
        feat = torch.cat([za * zb, torch.abs(za - zb)], dim=-1)
        loss = bce(head(feat).squeeze(-1), yb)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        losses.append(float(loss.item()))
        if step % 150 == 0 or step == 1:
            print(f"  step {step:4d}/{args.steps} | loss={np.mean(losses[-20:]):.4f}", flush=True)

    # Evaluate on unseen-unseen test pairs (cache unique test node embeddings once!)
    esm.eval()
    head.eval()
    te_uniq = sorted({int(x) for row in te_pairs for x in row})
    z_cache: dict[int, np.ndarray] = {}
    with torch.no_grad():
        for i in range(0, len(te_uniq), 8):
            chunk = te_uniq[i : i + 8]
            zc = _encode([seqs[nid] for nid in chunk]).cpu().numpy()
            for nid, vec in zip(chunk, zc):
                z_cache[nid] = vec
        za_t = torch.tensor(np.vstack([z_cache[int(a)] for a in te_pairs[:, 0]]), dtype=torch.float32, device=device)
        zb_t = torch.tensor(np.vstack([z_cache[int(b)] for b in te_pairs[:, 1]]), dtype=torch.float32, device=device)
        probs = torch.sigmoid(head(torch.cat([za_t * zb_t, torch.abs(za_t - zb_t)], dim=-1)).squeeze(-1)).cpu().numpy()

    roc = float(roc_auc_score(te_y, probs))
    pr = float(average_precision_score(te_y, probs))
    peak_vram = float(torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0

    # Save LoRA adapter weights + head only (compact ~5 MB instead of 1.3 GB full backbone!)
    lora_state = {k: v.detach().cpu() for k, v in esm.state_dict().items() if "lora_" in k}
    ckpt_path = CKPT_DIR / "esm2_650m_lora_ppi_v38.pt"
    torch.save({"lora_state_dict": lora_state, "head_state_dict": {k: v.cpu() for k, v in head.state_dict().items()}, "config": vars(args)}, ckpt_path)
    ckpt_sha = sha256_file(ckpt_path)

    art = {
        "benchmark_id": "esm2_650m_lora_ppi_v38_local",
        "provenance": prov,
        "model": "ESM-2 650M fp16 LoRA (end-to-end, local RTX 5050)",
        "seed": args.seed,
        "n_proteins": n_nodes,
        "max_len_aa": args.max_len,
        "split": "unseen_unseen_node_disjoint_20pct",
        "negative_sampling": "degree_matched_8_quantile_bins",
        "uniform_fallbacks": {"train": tr_fb, "test": te_fb},
        "n_train_pos": int(len(tr_pos)),
        "n_test_pos": int(len(te_pos)),
        "steps": args.steps,
        "batch_pairs": args.batch_pairs,
        "trainable_params": n_trainable,
        "total_params": n_total,
        "loss_start": round(float(np.mean(losses[:10])), 4),
        "loss_end": round(float(np.mean(losses[-20:])), 4),
        "peak_vram_gb": round(peak_vram, 2),
        "roc_auc": round(roc, 4),
        "pr_auc": round(pr, 4),
        "checkpoint_path": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": ckpt_sha,
        "runtime_seconds": round(time.perf_counter() - t0, 1),
        "in_silico_only": True,
        "experimentally_validated": False,
    }
    (MANIFEST_DIR / "esm2_650m_lora_v38.json").write_text(json.dumps(art, indent=2), encoding="utf-8")
    print(f"[DONE] Local ESM-2 650M LoRA: ROC={roc:.4f}, PR={pr:.4f}, peak_vram={peak_vram:.2f} GB, sha={ckpt_sha[:12]}, time={art['runtime_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
