"""Spatial graph construction, Moran's I, neighborhood enrichment, and LR cell-cell communication."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial import Delaunay, cKDTree
from torch_geometric.data import Data

CURATED_LR_PAIRS: list[tuple[str, str, str]] = [
    ("EGF", "EGFR", "MAPK/proliferative"),
    ("CXCL12", "CXCR4", "chemotaxis/immune"),
    ("CD274", "PDCD1", "immune_checkpoint"),
    ("VEGFA", "KDR", "angiogenesis"),
    ("TGFB1", "TGFBR1", "stromal_remodeling"),
    ("IL6", "IL6R", "inflammatory"),
]


def build_spatial_graph(
    coords: np.ndarray,
    features: np.ndarray,
    *,
    method: str = "knn",
    k_neighbors: int = 6,
    radius: float = 2.0,
) -> tuple[Data, list[tuple[int, int]]]:
    """Build a spatial adjacency graph from 2D tissue coordinates."""
    pts = np.asarray(coords, dtype=np.float64)
    n = pts.shape[0]
    tree = cKDTree(pts)
    edge_set: set[tuple[int, int]] = set()
    if method == "delaunay" and n >= 4:
        tri = Delaunay(pts)
        for simplex in tri.simplices:
            for a_i in range(3):
                for b_i in range(a_i + 1, 3):
                    i, j = int(simplex[a_i]), int(simplex[b_i])
                    if i != j:
                        edge_set.add((min(i, j), max(i, j)))
    elif method == "radius":
        for i in range(n):
            nbrs = tree.query_ball_point(pts[i], r=radius)
            for j in nbrs:
                if i != j:
                    edge_set.add((min(i, j), max(i, j)))
    else:
        k_eff = min(k_neighbors + 1, n)
        _, indices = tree.query(pts, k=k_eff)
        for i in range(n):
            row = np.atleast_1d(indices[i])
            for j in row:
                if i != int(j):
                    edge_set.add((min(i, int(j)), max(i, int(j))))

    edges_sorted = sorted(edge_set)
    u, v = [], []
    for i, j in edges_sorted:
        u.extend([i, j])
        v.extend([j, i])
    edge_index = (
        torch.tensor([u, v], dtype=torch.long) if u else torch.zeros((2, 0), dtype=torch.long)
    )
    data = Data(x=torch.tensor(features, dtype=torch.float32), edge_index=edge_index)
    return data, edges_sorted


def compute_morans_i(values: np.ndarray, edges: list[tuple[int, int]]) -> float:
    """Compute global Moran's I spatial autocorrelation statistic in [-1, 1]."""
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    if n < 3 or not edges:
        return 0.0
    xc = x - x.mean()
    denom = float(np.sum(xc**2))
    if denom < 1e-12:
        return 0.0
    # Undirected symmetric binary weights (each edge counted in both directions)
    num = 0.0
    for i, j in edges:
        num += 2.0 * xc[i] * xc[j]
    W = 2.0 * len(edges)
    return float(round((n / W) * (num / denom), 4))


def neighborhood_enrichment(
    labels: np.ndarray,
    edges: list[tuple[int, int]],
    domain_names: list[str],
    *,
    n_permutations: int = 99,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute permutation-based neighborhood enrichment z-scores between spatial domains."""
    lbl = np.asarray(labels, dtype=np.int64)
    c = len(domain_names)
    rng = np.random.default_rng(seed)

    def _counts(arr: np.ndarray) -> np.ndarray:
        mat = np.zeros((c, c), dtype=np.float64)
        for i, j in edges:
            a, b = int(arr[i]), int(arr[j])
            mat[a, b] += 1.0
            if a != b:
                mat[b, a] += 1.0
        return mat

    obs = _counts(lbl)
    perms = np.stack([_counts(rng.permutation(lbl)) for _ in range(n_permutations)], axis=0)
    mu = perms.mean(axis=0)
    sd = perms.std(axis=0) + 1e-6
    z = (obs - mu) / sd
    return {
        "domains": domain_names,
        "observed_contacts": np.round(obs, 1).tolist(),
        "zscore_matrix": np.round(z, 3).tolist(),
        "pvalue_matrix": np.round(
            (np.sum(np.abs(perms - mu) >= np.abs(obs - mu), axis=0) + 1.0) / (n_permutations + 1.0), 4
        ).tolist(),
        "n_permutations": int(n_permutations),
    }


def compute_morans_i_permutation(
    values: np.ndarray,
    edges: list[tuple[int, int]],
    *,
    n_permutations: int = 99,
    seed: int = 42,
) -> dict[str, float]:
    """Compute global Moran's I with a permutation-based two-sided p-value."""
    obs = compute_morans_i(values, edges)
    rng = np.random.default_rng(seed)
    x = np.asarray(values, dtype=np.float64)
    exceed = 0
    for _ in range(n_permutations):
        pi = compute_morans_i(rng.permutation(x), edges)
        if abs(pi) >= abs(obs):
            exceed += 1
    pval = (exceed + 1.0) / (n_permutations + 1.0)
    return {"morans_i": obs, "p_value": round(float(pval), 4), "n_permutations": int(n_permutations)}


def spatial_block_split(
    coords: np.ndarray,
    *,
    test_fraction: float = 0.25,
    n_blocks_x: int = 2,
    n_blocks_y: int = 2,
    test_block_idx: int = 0,
    buffer_radius: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Spatially blocked holdout split to prevent neighboring-spot leakage.

    Assigns spots to a ``n_blocks_x x n_blocks_y`` grid and holds out one entire spatial
    block as the test region, optionally discarding a spatial buffer strip around it from training.
    """
    pts = np.asarray(coords, dtype=np.float64)
    n = len(pts)
    xs = np.linspace(pts[:, 0].min(), pts[:, 0].max() + 1e-6, n_blocks_x + 1)
    ys = np.linspace(pts[:, 1].min(), pts[:, 1].max() + 1e-6, n_blocks_y + 1)
    bx = np.clip(np.digitize(pts[:, 0], xs) - 1, 0, n_blocks_x - 1)
    by = np.clip(np.digitize(pts[:, 1], ys) - 1, 0, n_blocks_y - 1)
    bid = by * n_blocks_x + bx
    te_mask = bid == (test_block_idx % (n_blocks_x * n_blocks_y))
    if te_mask.sum() < 10 or (~te_mask).sum() < 10:
        # Fallback to deterministic x-coordinate block quantile holdout
        thresh = float(np.quantile(pts[:, 0], 1.0 - test_fraction))
        te_mask = pts[:, 0] >= thresh
    tr_mask = ~te_mask
    n_buffered = 0
    if buffer_radius > 0.0 and te_mask.any():
        tree = cKDTree(pts[te_mask])
        dists, _ = tree.query(pts, k=1)
        buf_mask = tr_mask & (dists <= buffer_radius)
        n_buffered = int(buf_mask.sum())
        tr_mask = tr_mask & (~buf_mask)
    return tr_mask, te_mask, {
        "strategy": "spatial_block_holdout",
        "n_train": int(tr_mask.sum()),
        "n_test": int(te_mask.sum()),
        "n_buffered_excluded": n_buffered,
        "test_block_idx": int(test_block_idx),
        "buffer_radius": float(buffer_radius),
    }


def score_ligand_receptor_interactions(
    expr: np.ndarray,
    gene_names: list[str],
    edges: list[tuple[int, int]],
    cell_types: np.ndarray,
    type_names: list[str],
) -> list[dict[str, Any]]:
    """Compute spatially constrained mean ligand-receptor interaction scores across cell-type pairs."""
    g_idx = {g.upper(): i for i, g in enumerate(gene_names)}
    X = np.asarray(expr, dtype=np.float64)
    results: list[dict[str, Any]] = []
    for lig, rec, pathway in CURATED_LR_PAIRS:
        if lig not in g_idx or rec not in g_idx:
            continue
        li, ri = g_idx[lig], g_idx[rec]
        pair_scores: dict[tuple[int, int], list[float]] = {}
        for i, j in edges:
            # Bidirectional communication across touching spots
            for src, dst in ((i, j), (j, i)):
                score = float(np.sqrt(max(X[src, li], 0.0) * max(X[dst, ri], 0.0)))
                pair = (int(cell_types[src]), int(cell_types[dst]))
                pair_scores.setdefault(pair, []).append(score)
        best_pair, best_vals = max(pair_scores.items(), key=lambda kv: float(np.mean(kv[1])))
        results.append(
            {
                "ligand": lig,
                "receptor": rec,
                "pathway": pathway,
                "top_sender": type_names[best_pair[0]],
                "top_receiver": type_names[best_pair[1]],
                "mean_spatial_score": round(float(np.mean(best_vals)), 4),
            }
        )
    results.sort(key=lambda r: r["mean_spatial_score"], reverse=True)
    return results


def load_10x_visium_directory(visium_dir: str | Path, *, max_spots: int = 800, n_hvg: int = 100, seed: int = 42) -> dict[str, Any]:
    """Load real 10x Genomics Space Ranger Visium output (matrix.mtx.gz + tissue_positions_list.csv)."""
    import csv
    import gzip
    from scipy.io import mmread

    base = Path(visium_dir)
    mtx = base / "filtered_feature_bc_matrix" / "matrix.mtx.gz"
    bcs = base / "filtered_feature_bc_matrix" / "barcodes.tsv.gz"
    feats = base / "filtered_feature_bc_matrix" / "features.tsv.gz"
    pos_file = base / "spatial" / "tissue_positions_list.csv"
    if not pos_file.exists():
        pos_file = base / "spatial" / "tissue_positions.csv"
    with gzip.open(bcs, "rt", encoding="utf-8") as fh:
        barcodes = [ln.strip() for ln in fh]
    with gzip.open(feats, "rt", encoding="utf-8") as fh:
        gene_names = [ln.strip().split("\t")[1] for ln in fh]
    pos_map: dict[str, tuple[int, float, float]] = {}
    with pos_file.open("r", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if len(row) >= 6 and row[1] in {"0", "1"}:
                pos_map[row[0]] = (int(row[1]), float(row[4]), float(row[5]))
    valid = [i for i, b in enumerate(barcodes) if b in pos_map and pos_map[b][0] == 1]
    coords = np.array([[pos_map[barcodes[i]][1], pos_map[barcodes[i]][2]] for i in valid], dtype=np.float32)
    csc = mmread(mtx).tocsc()[:, valid].T.tocsr()
    totals = np.maximum(np.asarray(csc.sum(axis=1)).ravel(), 1.0)
    gsums = np.asarray(csc.sum(axis=0)).ravel()
    top_pool = np.argsort(-gsums)[: min(600, csc.shape[1])]
    dense = np.log1p(csc[:, top_pool].toarray().astype(np.float32) / totals[:, None] * 1e4)
    hvg_local = np.argsort(-dense.var(axis=0))[: min(n_hvg, dense.shape[1])]
    X_hvg = dense[:, hvg_local]
    hvg_names = [gene_names[int(top_pool[int(j)])] for j in hvg_local]
    rng = np.random.default_rng(seed)
    sidx = np.sort(rng.choice(X_hvg.shape[0], size=min(max_spots, X_hvg.shape[0]), replace=False))
    return {
        "coords": coords[sidx],
        "expression": X_hvg[sidx],
        "gene_names": hvg_names,
        "full_shape": [len(valid), len(gene_names)],
    }


def generate_synthetic_visium_tissue(
    *, grid_size: int = 10, seed: int = 42
) -> dict[str, Any]:
    """Generate a clearly labeled synthetic 2D tissue grid (Tumor Core / Immune Niche / Stroma)."""
    rng = np.random.default_rng(seed)
    genes = [
        "EPCAM", "KRAS", "EGFR", "EGF", "VEGFA", "KDR",
        "CD3D", "PDCD1", "CD274", "CXCL12", "CXCR4",
        "COL1A1", "TGFB1", "TGFBR1", "IL6", "IL6R",
    ]
    domain_names = ["tumor_core", "immune_niche", "stroma"]
    coords, labels, expr_rows = [], [], []
    center = (grid_size - 1) / 2.0
    for y in range(grid_size):
        for x in range(grid_size):
            coords.append([float(x), float(y)])
            d = float(np.hypot(x - center, y - center))
            if d < grid_size * 0.28:
                dom = 0  # tumor core
            elif d < grid_size * 0.44:
                dom = 1  # immune boundary niche
            else:
                dom = 2  # stroma
            labels.append(dom)
            base = np.full(len(genes), 0.6, dtype=np.float32)
            if dom == 0:
                base[[0, 1, 2, 3, 4, 8]] += [3.0, 2.2, 2.5, 2.1, 2.0, 1.8]
            elif dom == 1:
                base[[6, 7, 9, 10, 14, 15]] += [2.8, 2.2, 1.9, 2.3, 1.7, 1.8]
            else:
                base[[5, 9, 11, 12, 13]] += [1.7, 1.6, 3.2, 2.3, 2.0]
            # Higher measurement noise makes spatial smoothing valuable over single-spot expression
            row = np.maximum(0.0, base + rng.normal(0.0, 1.15, size=len(genes)))
            expr_rows.append(row)

    return {
        "dataset_id": "asclepia_synthetic_visium_v0.6",
        "is_synthetic": True,
        "coords": np.asarray(coords, dtype=np.float32),
        "expression": np.asarray(expr_rows, dtype=np.float32),
        "gene_names": genes,
        "labels": np.asarray(labels, dtype=np.int64),
        "domain_names": domain_names,
    }
