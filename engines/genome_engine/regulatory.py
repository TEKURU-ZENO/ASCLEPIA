"""Regulatory element scanning (CpG islands, splice sites, promoters) and Transformer DNA classifier."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn

from engines.genome_engine.variants import validate_dna


def scan_regulatory_features(dna_seq: str, *, window: int = 200) -> dict[str, Any]:
    """Identify CpG islands (Gardiner-Garden criteria), canonical GT-AG splice motifs, and TATA boxes."""
    seq = validate_dna(dna_seq)
    n = len(seq)
    w = min(window, n)
    cpg_islands: list[dict[str, Any]] = []
    step = max(20, w // 4)
    for start in range(0, max(1, n - w + 1), step):
        seg = seq[start : start + w]
        c_cnt = seg.count("C")
        g_cnt = seg.count("G")
        gc_frac = (c_cnt + g_cnt) / max(len(seg), 1)
        expected_cpg = (c_cnt * g_cnt) / max(len(seg), 1)
        obs_exp = seg.count("CG") / max(expected_cpg, 1e-6)
        if gc_frac >= 0.5 and obs_exp >= 0.6:
            cpg_islands.append({"start": start, "end": start + w, "gc": round(gc_frac, 3), "obs_exp_cpg": round(obs_exp, 3)})

    gt_sites = [i for i in range(n - 1) if seq[i : i + 2] == "GT"]
    ag_sites = [i for i in range(n - 1) if seq[i : i + 2] == "AG"]
    tata_boxes = [i for i in range(n - 5) if seq[i : i + 6] in {"TATAAA", "TATAWA", "TATATA"}]
    kozak_hits = [i for i in range(n - 9) if seq[i + 6 : i + 9] == "ATG" and seq[i + 3] in {"A", "G"}]
    gc_total = (seq.count("G") + seq.count("C")) / max(n, 1)

    return {
        "sequence_length": n,
        "gc_content": round(gc_total, 4),
        "n_cpg_dinucleotides": seq.count("CG"),
        "cpg_islands": cpg_islands[:10],
        "n_donor_gt_motifs": len(gt_sites),
        "n_acceptor_ag_motifs": len(ag_sites),
        "tata_box_positions": tata_boxes[:10],
        "kozak_start_candidates": kozak_hits[:10],
    }


def simulate_evolutionary_trajectory(
    dna_seq: str, *, steps: int = 8, mutation_rate: float = 0.03, seed: int = 42
) -> dict[str, Any]:
    """Simulate a discrete-time Kimura-inspired evolutionary trajectory tracking GC, CpG, and fitness proxy."""
    rng = np.random.default_rng(seed)
    bases = ["A", "C", "G", "T"]
    transitions = {"A": "G", "G": "A", "C": "T", "T": "C"}
    seq = list(validate_dna(dna_seq))
    n = len(seq)
    ref_seq = "".join(seq)
    trajectory: list[dict[str, Any]] = []
    for t in range(steps + 1):
        cur = "".join(seq)
        div = sum(1 for a, b in zip(ref_seq, cur) if a != b) / max(n, 1)
        gc = (cur.count("G") + cur.count("C")) / max(n, 1)
        # Mild stabilizing selection proxy decaying with sequence divergence
        fitness = float(np.exp(-2.2 * div))
        trajectory.append({"generation": t, "divergence": round(div, 4), "gc_content": round(gc, 4), "fitness_proxy": round(fitness, 4)})
        if t < steps:
            n_mut = max(1, int(round(n * mutation_rate)))
            for pos in rng.choice(n, size=min(n_mut, n), replace=False):
                b = seq[int(pos)]
                if b not in transitions:
                    continue
                # Transition bias ~2:1 over transversion (realistic vertebrate mutation spectrum)
                if rng.random() < 0.67:
                    seq[int(pos)] = transitions[b]
                else:
                    tv = [x for x in bases if x != b and x != transitions[b]]
                    seq[int(pos)] = tv[int(rng.integers(0, len(tv)))]
    return {"initial_length": n, "steps": steps, "trajectory": trajectory}


class DNASequenceTransformer(nn.Module):
    """Lightweight PyTorch Transformer sequence classifier for regulatory / functional DNA tasks."""

    def __init__(self, vocab_size: int = 5, d_model: int = 32, nhead: int = 4, num_classes: int = 2, max_len: int = 256) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Linear(d_model, num_classes)
        self.max_len = max_len

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = min(input_ids.size(1), self.max_len)
        x = input_ids[:, :seq_len]
        pos = torch.arange(seq_len, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        h = self.encoder(h)
        return self.head(h.mean(dim=1))


def encode_dna_ids(seq: str, max_len: int = 128) -> torch.Tensor:
    lut = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}
    clean = validate_dna(seq)[:max_len]
    arr = [lut.get(ch, 4) for ch in clean]
    if len(arr) < max_len:
        arr.extend([4] * (max_len - len(arr)))
    return torch.tensor(arr, dtype=torch.long)
