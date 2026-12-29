"""PPI graph construction, leak-free node-disjoint splitting, degree-matched negatives, and evaluation.

Scientific integrity guarantees (remediated post-audit v3.0):
1. No silent fallback that breaks node-disjointness (retries deterministic partitions or raises).
2. Primary inductive test negatives match the EXACT endpoint population rule as test positives:
   every pair has at least one endpoint in ``test_nodes``.
3. Reports THREE distinct inductive evaluation populations separately:
   - ``inductive_primary`` (at least one endpoint in ``test_nodes``)
   - ``inductive_seen_unseen`` (exactly one endpoint in ``test_nodes``)
   - ``inductive_unseen_unseen`` (both endpoints in ``test_nodes``)
4. Supports both endpoint-matched random negatives AND training-degree-matched negatives,
   with explicit per-bin sampling diagnostics.
5. Distinguishes sequence-only models from graph-assisted models.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

from models.protein.ppi_gnn import GATPPI, GraphSAGEPPI, InductivePPIHead


class _SimpleGraphData:
    """Lightweight fallback graph container when torch_geometric cannot be imported."""

    def __init__(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor | None = None) -> None:
        self.x = x
        self.edge_index = edge_index
        self.edge_attr = edge_attr

    @property
    def num_nodes(self) -> int:
        return int(self.x.size(0))

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.size(1))


def _make_graph_data(x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor | None = None) -> Any:
    try:
        from torch_geometric.data import Data

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    except Exception:
        return _SimpleGraphData(x=x, edge_index=edge_index, edge_attr=edge_attr)


def build_ppi_graph(
    protein_ids: list[str],
    embeddings: np.ndarray,
    interactions: list[tuple[str, str, float]],
) -> tuple[Any, nx.Graph, dict[str, int]]:
    """Build PyTorch Geometric and NetworkX PPI graphs from sequences & interactions."""
    id_to_idx = {pid: i for i, pid in enumerate(protein_ids)}
    g = nx.Graph()
    for pid in protein_ids:
        g.add_node(pid)
    edges_u: list[int] = []
    edges_v: list[int] = []
    weights: list[float] = []
    for a, b, score in interactions:
        if a in id_to_idx and b in id_to_idx and a != b:
            if not g.has_edge(a, b):
                g.add_edge(a, b, weight=float(score))
                u, v = id_to_idx[a], id_to_idx[b]
                edges_u.extend([u, v])
                edges_v.extend([v, u])
                weights.extend([float(score), float(score)])
    edge_index = (
        torch.tensor([edges_u, edges_v], dtype=torch.long)
        if edges_u
        else torch.zeros((2, 0), dtype=torch.long)
    )
    edge_attr = torch.tensor(weights, dtype=torch.float32)
    x = torch.tensor(embeddings, dtype=torch.float32)
    data = _make_graph_data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    return data, g, id_to_idx


def valid_inductive_negative(
    u: int,
    v: int,
    test_nodes: set[int],
    positive_set: set[tuple[int, int]],
    *,
    mode: str = "any_unseen",
) -> bool:
    """Validate whether (u, v) is a legal inductive negative for the requested endpoint mode.

    Modes:
    - ``any_unseen``: at least one endpoint in ``test_nodes``
    - ``seen_unseen``: exactly one endpoint in ``test_nodes``
    - ``unseen_unseen``: both endpoints in ``test_nodes``
    """
    if u == v:
        return False
    pair = (min(u, v), max(u, v))
    if pair in positive_set:
        return False
    in_u = u in test_nodes
    in_v = v in test_nodes
    if mode == "any_unseen":
        return in_u or in_v
    if mode == "seen_unseen":
        return in_u != in_v
    if mode == "unseen_unseen":
        return in_u and in_v
    raise ValueError(f"Unknown negative mode: {mode}")


def _sample_train_negatives(
    train_nodes: set[int],
    positive_set: set[tuple[int, int]],
    n_samples: int,
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    allowed = sorted(train_nodes)
    neg: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    max_attempts = max(n_samples * 50, 200)
    attempts = 0
    while len(neg) < n_samples and attempts < max_attempts:
        attempts += 1
        u = int(rng.choice(allowed))
        v = int(rng.choice(allowed))
        if u == v:
            continue
        pair = (min(u, v), max(u, v))
        if pair not in positive_set and pair not in seen:
            seen.add(pair)
            neg.append(pair)
    return neg


def _sample_inductive_negatives(
    n_nodes: int,
    test_nodes: set[int],
    train_nodes: set[int],
    positive_set: set[tuple[int, int]],
    n_samples: int,
    rng: np.random.Generator,
    *,
    mode: str = "any_unseen",
    exclude: set[tuple[int, int]] | None = None,
) -> list[tuple[int, int]]:
    """Sample unique inductive negatives strictly matching the declared endpoint rule."""
    te_list = sorted(test_nodes)
    tr_list = sorted(train_nodes)
    all_list = list(range(n_nodes))
    blocked = set(positive_set) | set(exclude or set())
    neg: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    max_attempts = max(n_samples * 80, 400)
    attempts = 0
    while len(neg) < n_samples and attempts < max_attempts:
        attempts += 1
        if mode == "unseen_unseen":
            u = int(rng.choice(te_list))
            v = int(rng.choice(te_list))
        elif mode == "seen_unseen":
            if not tr_list or not te_list:
                break
            u = int(rng.choice(tr_list))
            v = int(rng.choice(te_list))
        else:
            # Draw at least one endpoint from test_nodes; second from all nodes
            u = int(rng.choice(te_list))
            v = int(rng.choice(all_list))
        pair = (min(u, v), max(u, v))
        if pair not in blocked and pair not in seen and valid_inductive_negative(u, v, test_nodes, positive_set, mode=mode):
            seen.add(pair)
            neg.append(pair)
    return neg


def _degree_bin(deg: int, quantiles: tuple[int, int] = (5, 15)) -> int:
    if deg == 0:
        return 0
    if deg <= quantiles[0]:
        return 1
    if deg <= quantiles[1]:
        return 2
    return 3


def sample_degree_matched_inductive_negatives(
    pos_edges: list[tuple[int, int]],
    train_nodes: set[int],
    test_nodes: set[int],
    train_degrees: dict[int, int],
    all_positive_set: set[tuple[int, int]],
    rng: np.random.Generator,
    *,
    mode: str = "any_unseen",
) -> tuple[list[tuple[int, int]], dict[str, Any]]:
    """Sample negatives matched to positive-pair training-degree bin profiles.

    IMPORTANT: Unseen nodes always have training-graph degree 0 (bin 0), so for
    ``seen_unseen`` pairs we match the *seen* endpoint's training-graph degree bin,
    and for ``unseen_unseen`` pairs both endpoints are strictly in bin 0.
    This prevents leaking test-graph degrees while eliminating train-degree hub shortcuts.
    """
    seen_degs = sorted(train_degrees.get(n, 0) for n in train_nodes)
    if len(seen_degs) >= 4:
        q1 = max(1, int(np.percentile(seen_degs, 33)))
        q2 = max(q1 + 1, int(np.percentile(seen_degs, 66)))
    else:
        q1, q2 = 3, 8
    qs = (q1, q2)

    nodes_by_bin: dict[int, list[int]] = {0: [], 1: [], 2: [], 3: []}
    for n in sorted(train_nodes):
        nodes_by_bin[_degree_bin(train_degrees.get(n, 0), qs)].append(n)

    te_list = sorted(test_nodes)
    all_pos_bins: Counter[tuple[int, int]] = Counter()
    matched_count = 0
    fallback_count = 0
    neg: list[tuple[int, int]] = []
    seen_neg: set[tuple[int, int]] = set()

    for u, v in pos_edges:
        b1, b2 = _degree_bin(train_degrees.get(u, 0), qs), _degree_bin(train_degrees.get(v, 0), qs)
        key = (min(b1, b2), max(b1, b2))
        all_pos_bins[key] += 1

        # Determine whether this pair is seen-unseen or unseen-unseen
        pair_mode = "unseen_unseen" if (u in test_nodes and v in test_nodes) else "seen_unseen"
        if mode != "any_unseen":
            pair_mode = mode

        chosen: tuple[int, int] | None = None
        if pair_mode == "unseen_unseen":
            for _ in range(120):
                a, b = int(rng.choice(te_list)), int(rng.choice(te_list))
                p = (min(a, b), max(a, b))
                if a != b and p not in all_positive_set and p not in seen_neg:
                    chosen = p
                    break
            if chosen:
                matched_count += 1
        else:
            seen_ep = u if u in train_nodes else v
            target_bin = _degree_bin(train_degrees.get(seen_ep, 0), qs)
            pool = nodes_by_bin.get(target_bin, [])
            if pool:
                for _ in range(120):
                    a = int(rng.choice(pool))
                    b = int(rng.choice(te_list))
                    p = (min(a, b), max(a, b))
                    if p not in all_positive_set and p not in seen_neg:
                        chosen = p
                        break
            if chosen:
                matched_count += 1
            else:
                # Documented fallback inside strictly matched endpoint rule (still seen-unseen!)
                tr_list = sorted(train_nodes)
                for _ in range(120):
                    a = int(rng.choice(tr_list))
                    b = int(rng.choice(te_list))
                    p = (min(a, b), max(a, b))
                    if p not in all_positive_set and p not in seen_neg:
                        chosen = p
                        break
                if chosen:
                    fallback_count += 1

        if chosen is not None:
            seen_neg.add(chosen)
            neg.append(chosen)

    neg_bins: Counter[tuple[int, int]] = Counter()
    for u, v in neg:
        b1, b2 = _degree_bin(train_degrees.get(u, 0), qs), _degree_bin(train_degrees.get(v, 0), qs)
        neg_bins[(min(b1, b2), max(b1, b2))] += 1

    diagnostics = {
        "strategy": "train_degree_bin_matched",
        "degree_bin_thresholds": {"q33": q1, "q66": q2},
        "n_positives": len(pos_edges),
        "n_negatives_sampled": len(neg),
        "exact_bin_matched": matched_count,
        "fallback_same_endpoint_rule": fallback_count,
        "positive_bin_profile": {str(k): int(v) for k, v in sorted(all_pos_bins.items())},
        "negative_bin_profile": {str(k): int(v) for k, v in sorted(neg_bins.items())},
    }
    return neg, diagnostics


def node_disjoint_edge_split(
    n_nodes: int,
    edge_index: torch.Tensor,
    *,
    test_node_frac: float = 0.25,
    seed: int = 42,
    negative_strategy: str = "matched_random",
    max_partition_attempts: int = 20,
) -> dict[str, Any]:
    """Split PPI edges strictly by protein nodes — NO invalid fallback!

    Guarantees:
    - ZERO ``test_nodes`` appear in ``train_pos``, ``train_neg``, or ``train_mp_edge_index``.
    - 100% of ``test_pos`` and ``test_neg`` have at least one endpoint in ``test_nodes``.
    - ``seen_unseen`` and ``unseen_unseen`` subgroups are returned separately.
    """
    all_pos: set[tuple[int, int]] = set()
    arr = edge_index.cpu().numpy()
    for i in range(arr.shape[1]):
        u, v = int(arr[0, i]), int(arr[1, i])
        if u != v:
            all_pos.add((min(u, v), max(u, v)))

    if len(all_pos) < 4 or n_nodes < 4:
        raise ValueError(f"Insufficient graph size for node-disjoint split: nodes={n_nodes}, edges={len(all_pos)}")

    n_test = max(2, int(round(n_nodes * test_node_frac)))
    chosen: tuple[set[int], set[int], list[tuple[int, int]], list[tuple[int, int]]] | None = None
    used_attempt = 0
    for attempt in range(max_partition_attempts):
        rng = np.random.default_rng(seed + attempt * 997)
        perm = rng.permutation(n_nodes)
        te_nodes = set(int(i) for i in perm[:n_test])
        tr_nodes = set(int(i) for i in perm[n_test:])
        tr_pos = [e for e in sorted(all_pos) if e[0] in tr_nodes and e[1] in tr_nodes]
        te_pos = [e for e in sorted(all_pos) if e[0] in te_nodes or e[1] in te_nodes]
        if len(tr_pos) >= 2 and len(te_pos) >= 2:
            chosen = (tr_nodes, te_nodes, tr_pos, te_pos)
            used_attempt = attempt
            break

    if chosen is None:
        raise ValueError(
            f"Could not produce a valid node-disjoint split after {max_partition_attempts} attempts "
            f"(nodes={n_nodes}, edges={len(all_pos)}, test_node_frac={test_node_frac})."
        )

    train_nodes, test_nodes, train_pos, test_pos = chosen
    rng = np.random.default_rng(seed + used_attempt * 997 + 17)

    # Compute training-graph-only degrees (zero test-label leakage!)
    train_degrees: dict[int, int] = {n: 0 for n in range(n_nodes)}
    for u, v in train_pos:
        train_degrees[u] += 1
        train_degrees[v] += 1

    # Partition test positives into explicit subgroups
    test_pos_seen_unseen = [e for e in test_pos if (e[0] in test_nodes) != (e[1] in test_nodes)]
    test_pos_unseen_unseen = [e for e in test_pos if e[0] in test_nodes and e[1] in test_nodes]

    # Sample training negatives strictly from train_nodes
    train_neg = _sample_train_negatives(train_nodes, all_pos, len(train_pos), rng)

    # Sample endpoint-matched test negatives (random & degree-matched)
    test_neg_random = _sample_inductive_negatives(
        n_nodes, test_nodes, train_nodes, all_pos, len(test_pos), rng, mode="any_unseen"
    )
    test_neg_dm, dm_diag = sample_degree_matched_inductive_negatives(
        test_pos, train_nodes, test_nodes, train_degrees, all_pos, rng, mode="any_unseen"
    )
    test_neg_seen_unseen = _sample_inductive_negatives(
        n_nodes, test_nodes, train_nodes, all_pos, len(test_pos_seen_unseen), rng, mode="seen_unseen"
    )
    test_neg_unseen_unseen = _sample_inductive_negatives(
        n_nodes, test_nodes, train_nodes, all_pos, len(test_pos_unseen_unseen), rng, mode="unseen_unseen"
    )

    primary_test_neg = test_neg_dm if negative_strategy == "degree_matched" else test_neg_random

    mp_u, mp_v = [], []
    for u, v in train_pos:
        mp_u.extend([u, v])
        mp_v.extend([v, u])
    train_mp_edge_index = (
        torch.tensor([mp_u, mp_v], dtype=torch.long)
        if mp_u
        else torch.zeros((2, 0), dtype=torch.long)
    )
    return {
        "train_nodes": sorted(train_nodes),
        "test_nodes": sorted(test_nodes),
        "partition_attempt": used_attempt,
        "negative_strategy": negative_strategy,
        "train_mp_edge_index": train_mp_edge_index,
        "train_degrees": train_degrees,
        "train_pos": train_pos,
        "train_neg": train_neg,
        "test_pos": test_pos,
        "test_neg": primary_test_neg,
        "test_neg_matched_random": test_neg_random,
        "test_neg_degree_matched": test_neg_dm,
        "degree_match_diagnostics": dm_diag,
        "subgroups": {
            "seen_unseen": {"pos": test_pos_seen_unseen, "neg": test_neg_seen_unseen},
            "unseen_unseen": {"pos": test_pos_unseen_unseen, "neg": test_neg_unseen_unseen},
        },
    }


def compute_link_metrics(
    y_true: np.ndarray, y_score: np.ndarray, *, k: int = 5, n_bootstrap: int = 200, seed: int = 42
) -> dict[str, Any]:
    """Compute ROC-AUC, PR-AUC, Precision@K, Recall@K, Brier score, ECE, and bootstrap 95% CI."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    has_both = len(np.unique(y_true)) == 2
    roc = float(roc_auc_score(y_true, y_score)) if has_both else 0.5
    pr = float(average_precision_score(y_true, y_score)) if has_both else float(np.mean(y_true))
    brier = float(np.mean((y_score - y_true) ** 2))

    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_score >= lo) & (y_score <= hi if i == 9 else y_score < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / max(len(y_true), 1)) * abs(
                float(np.mean(y_score[mask])) - float(np.mean(y_true[mask]))
            )

    order = np.argsort(-y_score)
    k_eff = min(k, len(y_true))
    top_k = y_true[order[:k_eff]]
    prec_k = float(np.mean(top_k)) if k_eff > 0 else 0.0
    rec_k = float(np.sum(top_k) / max(np.sum(y_true), 1))

    ci_low, ci_high = roc, roc
    if has_both and n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(n_bootstrap):
            idx = rng.integers(0, len(y_true), size=len(y_true))
            if len(np.unique(y_true[idx])) == 2:
                boots.append(float(roc_auc_score(y_true[idx], y_score[idx])))
        if boots:
            ci_low = float(np.percentile(boots, 2.5))
            ci_high = float(np.percentile(boots, 97.5))

    return {
        "roc_auc": round(roc, 4),
        "roc_auc_ci95": [round(ci_low, 4), round(ci_high, 4)],
        "pr_auc": round(pr, 4),
        f"precision_at_{k_eff}": round(prec_k, 4),
        f"recall_at_{k_eff}": round(rec_k, 4),
        "brier_score": round(brier, 4),
        "ece": round(float(ece), 4),
    }


def _edges_to_tensor(edges: list[tuple[int, int]]) -> torch.Tensor:
    if not edges:
        return torch.zeros((2, 0), dtype=torch.long)
    return torch.tensor([[e[0] for e in edges], [e[1] for e in edges]], dtype=torch.long)


def train_and_evaluate_ppi(
    data: Data,
    *,
    architecture: str = "graphsage",
    hidden_dim: int = 64,
    dropout: float = 0.2,
    epochs: int = 80,
    learning_rate: float = 0.005,
    test_node_frac: float = 0.25,
    negative_strategy: str = "degree_matched",
    seed: int = 42,
) -> dict[str, Any]:
    """Train a PPI model on a strictly matched node-disjoint split with subgroup reporting."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    split = node_disjoint_edge_split(
        data.x.size(0),
        data.edge_index,
        test_node_frac=test_node_frac,
        seed=seed,
        negative_strategy=negative_strategy,
    )

    train_edges = split["train_pos"] + split["train_neg"]
    train_y = torch.tensor(
        [1.0] * len(split["train_pos"]) + [0.0] * len(split["train_neg"]), dtype=torch.float32
    )
    test_edges = split["test_pos"] + split["test_neg"]
    test_y = np.array([1] * len(split["test_pos"]) + [0] * len(split["test_neg"]), dtype=np.int32)

    train_label_index = _edges_to_tensor(train_edges)
    test_label_index = _edges_to_tensor(test_edges)
    mp_ei = split["train_mp_edge_index"]

    in_dim = int(data.x.size(1))
    arch = architecture.lower()
    is_seq_only = arch == "inductive_head"
    if arch == "gat":
        model: nn.Module = GATPPI(in_dim, hidden_dim=hidden_dim, dropout=dropout)
    elif is_seq_only:
        model = InductivePPIHead(in_dim, hidden_dim=hidden_dim, dropout=dropout)
    else:
        model = GraphSAGEPPI(in_dim, hidden_dim=hidden_dim, dropout=dropout)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    losses: list[float] = []
    if train_label_index.size(1) > 0:
        model.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            logits = model(data.x, train_label_index) if is_seq_only else model(data.x, mp_ei, train_label_index)
            loss = loss_fn(logits, train_y)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

    def _score(edges: list[tuple[int, int]]) -> np.ndarray:
        if not edges:
            return np.zeros(0, dtype=np.float64)
        idx = _edges_to_tensor(edges)
        model.eval()
        with torch.no_grad():
            raw = model(data.x, idx) if is_seq_only else model(data.x, mp_ei, idx)
            return torch.sigmoid(raw).cpu().numpy()

    gnn_scores = _score(test_edges)

    emb_np = data.x.cpu().numpy()
    norms = np.linalg.norm(emb_np, axis=1, keepdims=True) + 1e-8
    emb_norm = emb_np / norms
    base_scores = np.array(
        [0.5 * (float(np.dot(emb_norm[u], emb_norm[v])) + 1.0) for u, v in test_edges],
        dtype=np.float64,
    )

    gnn_metrics = compute_link_metrics(test_y, gnn_scores, seed=seed)
    base_metrics = compute_link_metrics(test_y, base_scores, seed=seed)

    # Subgroup metrics
    subgroup_metrics: dict[str, Any] = {}
    for sg_name, sg in split["subgroups"].items():
        if sg["pos"] and sg["neg"]:
            sg_edges = sg["pos"] + sg["neg"]
            sg_y = np.array([1] * len(sg["pos"]) + [0] * len(sg["neg"]), dtype=np.int32)
            subgroup_metrics[sg_name] = {
                "n_pos": len(sg["pos"]),
                "n_neg": len(sg["neg"]),
                "model": compute_link_metrics(sg_y, _score(sg_edges), seed=seed),
            }

    return {
        "architecture": arch,
        "model_family": "sequence_only" if is_seq_only else "graph_assisted",
        "split_strategy": "node_disjoint",
        "negative_strategy": negative_strategy,
        "n_train_nodes": len(split["train_nodes"]),
        "n_test_nodes": len(split["test_nodes"]),
        "n_train_edges": len(train_edges),
        "n_test_edges": len(test_edges),
        "degree_match_diagnostics": split["degree_match_diagnostics"],
        "final_train_loss": round(losses[-1], 4) if losses else 0.0,
        "gnn_metrics": gnn_metrics,
        "baseline_cosine_metrics": base_metrics,
        "subgroup_metrics": subgroup_metrics,
        "model": model,
    }


def cluster_sequences_by_kmer_identity(
    sequences: list[str],
    *,
    k: int = 3,
    jaccard_threshold: float = 0.25,
) -> list[int]:
    """Greedy homology-aware clustering using amino-acid k-mer Jaccard similarity.

    Groups proteins sharing substantial k-mer overlap into the same cluster so
    cluster-disjoint splits prevent homologous sequence leakage between train and test.
    """
    n = len(sequences)
    if n == 0:
        return []
    kmer_sets: list[set[str]] = []
    for s in sequences:
        u = s.strip().upper()
        if len(u) < k:
            kmer_sets.append({u})
        else:
            kmer_sets.append({u[i : i + k] for i in range(len(u) - k + 1)})

    order = sorted(range(n), key=lambda i: -len(kmer_sets[i]))
    cluster_ids = [-1] * n
    rep_indices: list[int] = []
    for idx in order:
        ks = kmer_sets[idx]
        assigned = -1
        for cid, rep_i in enumerate(rep_indices):
            rks = kmer_sets[rep_i]
            inter = len(ks & rks)
            if inter == 0:
                continue
            union = len(ks | rks)
            if union > 0 and (inter / union) >= jaccard_threshold:
                assigned = cid
                break
        if assigned == -1:
            assigned = len(rep_indices)
            rep_indices.append(idx)
        cluster_ids[idx] = assigned
    return cluster_ids


def cluster_disjoint_edge_split(
    n_nodes: int,
    edge_index: torch.Tensor,
    cluster_ids: list[int],
    *,
    test_node_frac: float = 0.25,
    seed: int = 42,
    negative_strategy: str = "degree_matched",
    max_partition_attempts: int = 20,
) -> dict[str, Any]:
    """Strict homology-cluster-disjoint PPI split: whole clusters go exclusively to train OR test."""
    if len(cluster_ids) != n_nodes:
        raise ValueError(f"cluster_ids length {len(cluster_ids)} != n_nodes {n_nodes}")
    clusters_to_nodes: dict[int, list[int]] = {}
    for idx, cid in enumerate(cluster_ids):
        clusters_to_nodes.setdefault(int(cid), []).append(idx)
    all_cids = sorted(clusters_to_nodes.keys())

    all_pos: set[tuple[int, int]] = set()
    arr = edge_index.cpu().numpy()
    for i in range(arr.shape[1]):
        u, v = int(arr[0, i]), int(arr[1, i])
        if u != v:
            all_pos.add((min(u, v), max(u, v)))

    target_test = max(2, int(round(n_nodes * test_node_frac)))
    chosen = None
    used_attempt = 0
    for attempt in range(max_partition_attempts):
        rng = np.random.default_rng(seed + attempt * 997)
        perm_c = list(rng.permutation(all_cids))
        te_nodes: set[int] = set()
        te_cids: set[int] = set()
        for c in perm_c:
            if len(te_nodes) >= target_test:
                break
            te_cids.add(int(c))
            te_nodes.update(clusters_to_nodes[int(c)])
        tr_nodes = set(range(n_nodes)) - te_nodes
        tr_pos = [e for e in sorted(all_pos) if e[0] in tr_nodes and e[1] in tr_nodes]
        te_pos = [e for e in sorted(all_pos) if e[0] in te_nodes or e[1] in te_nodes]
        if len(tr_pos) >= 2 and len(te_pos) >= 2 and len(tr_nodes) >= 2 and len(te_nodes) >= 2:
            chosen = (tr_nodes, te_nodes, tr_pos, te_pos, te_cids)
            used_attempt = attempt
            break

    if chosen is None:
        raise ValueError(
            f"Could not produce a cluster-disjoint split (nodes={n_nodes}, clusters={len(all_cids)}, edges={len(all_pos)})."
        )

    train_nodes, test_nodes, train_pos, test_pos, test_cids = chosen
    train_cids = set(all_cids) - test_cids
    assert not (train_cids & test_cids), "Cluster leakage detected!"

    rng = np.random.default_rng(seed + used_attempt * 997 + 17)
    train_degrees: dict[int, int] = {n: 0 for n in range(n_nodes)}
    for u, v in train_pos:
        train_degrees[u] += 1
        train_degrees[v] += 1

    test_pos_su = [e for e in test_pos if (e[0] in test_nodes) != (e[1] in test_nodes)]
    test_pos_uu = [e for e in test_pos if e[0] in test_nodes and e[1] in test_nodes]

    train_neg = _sample_train_negatives(train_nodes, all_pos, len(train_pos), rng)
    test_neg_random = _sample_inductive_negatives(n_nodes, test_nodes, train_nodes, all_pos, len(test_pos), rng, mode="any_unseen")
    test_neg_dm, dm_diag = sample_degree_matched_inductive_negatives(
        test_pos, train_nodes, test_nodes, train_degrees, all_pos, rng, mode="any_unseen"
    )
    test_neg_su = _sample_inductive_negatives(n_nodes, test_nodes, train_nodes, all_pos, len(test_pos_su), rng, mode="seen_unseen")
    test_neg_uu = _sample_inductive_negatives(n_nodes, test_nodes, train_nodes, all_pos, len(test_pos_uu), rng, mode="unseen_unseen")

    primary_test_neg = test_neg_dm if negative_strategy == "degree_matched" else test_neg_random
    mp_u, mp_v = [], []
    for u, v in train_pos:
        mp_u.extend([u, v])
        mp_v.extend([v, u])
    train_mp_edge_index = torch.tensor([mp_u, mp_v], dtype=torch.long) if mp_u else torch.zeros((2, 0), dtype=torch.long)
    return {
        "split_type": "cluster_disjoint",
        "n_clusters_total": len(all_cids),
        "n_train_clusters": len(train_cids),
        "n_test_clusters": len(test_cids),
        "train_nodes": sorted(train_nodes),
        "test_nodes": sorted(test_nodes),
        "partition_attempt": used_attempt,
        "negative_strategy": negative_strategy,
        "train_mp_edge_index": train_mp_edge_index,
        "train_degrees": train_degrees,
        "train_pos": train_pos,
        "train_neg": train_neg,
        "test_pos": test_pos,
        "test_neg": primary_test_neg,
        "test_neg_matched_random": test_neg_random,
        "test_neg_degree_matched": test_neg_dm,
        "degree_match_diagnostics": dm_diag,
        "subgroups": {
            "seen_unseen": {"pos": test_pos_su, "neg": test_neg_su},
            "unseen_unseen": {"pos": test_pos_uu, "neg": test_neg_uu},
        },
    }


def fit_temperature_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit a single positive temperature scalar T > 0 on a held-out validation fold (minimizing NLL)."""
    from scipy.optimize import minimize_scalar

    z = np.asarray(val_logits, dtype=np.float64)
    y = np.asarray(val_labels, dtype=np.float64)
    if len(z) < 4 or len(np.unique(y)) < 2:
        return 1.0

    def _nll(log_t: float) -> float:
        t = float(np.exp(np.clip(log_t, -3.0, 3.0)))
        s = z / t
        # Numerically stable BCE with logits
        return float(np.mean(np.maximum(s, 0.0) - s * y + np.log1p(np.exp(-np.abs(s)))))

    res = minimize_scalar(_nll, bounds=(-2.5, 2.5), method="bounded")
    return float(np.exp(res.x))


def apply_temperature_scaling(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Convert raw logits to calibrated probabilities using fitted temperature T."""
    s = np.clip(np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-4), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-s))
