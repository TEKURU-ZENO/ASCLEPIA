"""Evolutionary conservation scoring, K2P distance matrix, and UPGMA phylogeny."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np


def shannon_conservation(aligned_sequences: list[str]) -> dict[str, Any]:
    """Compute per-column Shannon entropy and normalized conservation score (1 - H/H_max)."""
    if not aligned_sequences:
        return {"length": 0, "conservation_scores": [], "mean_conservation": 0.0}
    length = len(aligned_sequences[0])
    if any(len(s) != length for s in aligned_sequences):
        raise ValueError("All aligned sequences must have identical length.")
    alphabet_log = math.log2(4.0)
    scores: list[float] = []
    for col in range(length):
        bases = [s[col].upper() for s in aligned_sequences if s[col] not in {"-", "."}]
        if not bases:
            scores.append(0.0)
            continue
        counts = Counter(bases)
        total = float(len(bases))
        entropy = -sum((c / total) * math.log2(c / total) for c in counts.values())
        cons = max(0.0, min(1.0, 1.0 - entropy / alphabet_log))
        scores.append(round(cons, 4))
    return {
        "length": length,
        "n_sequences": len(aligned_sequences),
        "conservation_scores": scores,
        "mean_conservation": round(float(np.mean(scores)), 4),
    }


def kimura_2p_distance(seq_a: str, seq_b: str) -> float:
    """Compute Kimura 2-parameter (K2P) evolutionary distance between two aligned DNA sequences."""
    if len(seq_a) != len(seq_b):
        raise ValueError("Sequences must be aligned with equal length for K2P distance.")
    transitions = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}
    valid_pairs = 0
    ts = 0
    tv = 0
    for a, b in zip(seq_a.upper(), seq_b.upper()):
        if a in "ACGT" and b in "ACGT":
            valid_pairs += 1
            if a != b:
                if (a, b) in transitions:
                    ts += 1
                else:
                    tv += 1
    if valid_pairs == 0:
        return 0.0
    p = ts / valid_pairs
    q = tv / valid_pairs
    term1 = 1.0 - 2.0 * p - q
    term2 = 1.0 - 2.0 * q
    if term1 <= 0.0 or term2 <= 0.0:
        return 3.0  # saturated divergence cap
    d = -0.5 * math.log(term1) - 0.25 * math.log(term2)
    return round(max(0.0, float(d)), 5)


def pairwise_k2p_matrix(names: list[str], aligned_sequences: list[str]) -> dict[str, Any]:
    n = len(names)
    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = kimura_2p_distance(aligned_sequences[i], aligned_sequences[j])
            mat[i, j] = mat[j, i] = d
    return {"names": names, "matrix": np.round(mat, 5).tolist()}


def upgma_newick(names: list[str], distance_matrix: list[list[float]]) -> str:
    """Construct a Newick tree string from a pairwise distance matrix via UPGMA."""
    n = len(names)
    if n == 0:
        return ";"
    if n == 1:
        return f"{names[0]};"
    clusters: dict[int, tuple[str, int, float]] = {i: (names[i], 1, 0.0) for i in range(n)}
    dists: dict[tuple[int, int], float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            dists[(i, j)] = float(distance_matrix[i][j])
    next_id = n
    while len(clusters) > 1:
        pair = min(dists, key=dists.get)
        i, j = pair
        d_ij = dists[pair]
        height = d_ij / 2.0
        ni_label, ni_sz, ni_h = clusters[i]
        nj_label, nj_sz, nj_h = clusters[j]
        bi = max(0.0, height - ni_h)
        bj = max(0.0, height - nj_h)
        new_label = f"({ni_label}:{bi:.4f},{nj_label}:{bj:.4f})"
        new_sz = ni_sz + nj_sz
        remaining = [k for k in clusters if k not in (i, j)]
        for k in remaining:
            dik = dists[(min(i, k), max(i, k))]
            djk = dists[(min(j, k), max(j, k))]
            dists[(min(k, next_id), max(k, next_id))] = (dik * ni_sz + djk * nj_sz) / new_sz
        for key in list(dists):
            if i in key or j in key:
                del dists[key]
        del clusters[i]
        del clusters[j]
        clusters[next_id] = (new_label, new_sz, height)
        next_id += 1
    root_label = next(iter(clusters.values()))[0]
    return f"{root_label};"
