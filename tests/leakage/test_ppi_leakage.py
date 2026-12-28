"""Adversarial leakage & integrity tests catching split shortcuts and silent fallbacks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from agents import AsclepiaOrchestrator
from engines.protein_engine.ppi import (
    build_ppi_graph,
    node_disjoint_edge_split,
    valid_inductive_negative,
)

ROOT = Path(__file__).resolve().parents[2]


def _make_graph(n_nodes: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    ids = [f"P{i}" for i in range(n_nodes)]
    embs = rng.normal(size=(n_nodes, 16)).astype(np.float32)
    edges = []
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if rng.random() < 0.18:
                edges.append((ids[i], ids[j], 0.8))
    data, _, _ = build_ppi_graph(ids, embs, edges)
    return data


@pytest.mark.parametrize("neg_strategy", ["matched_random", "degree_matched"])
def test_strict_node_disjoint_and_endpoint_matched_negatives(neg_strategy: str):
    data = _make_graph(45, seed=42)
    sp = node_disjoint_edge_split(
        data.x.size(0), data.edge_index, test_node_frac=0.25, seed=42, negative_strategy=neg_strategy
    )
    train_nodes = set(sp["train_nodes"])
    test_nodes = set(sp["test_nodes"])
    assert train_nodes.isdisjoint(test_nodes)

    all_pos = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in data.edge_index.t().tolist()}

    # ZERO test_nodes in training positives, negatives, or message-passing graph!
    for u, v in sp["train_pos"] + sp["train_neg"]:
        assert u in train_nodes and v in train_nodes
    mp_nodes = set(sp["train_mp_edge_index"].flatten().tolist())
    assert mp_nodes.isdisjoint(test_nodes)

    # 100% of test_pos AND test_neg match (u in test_nodes or v in test_nodes)!
    for u, v in sp["test_pos"]:
        assert u in test_nodes or v in test_nodes
    for u, v in sp["test_neg"]:
        assert valid_inductive_negative(u, v, test_nodes, all_pos, mode="any_unseen")

    # Zero duplicates and zero overlap between pos & neg!
    assert len(set(sp["test_neg"])) == len(sp["test_neg"])
    assert set(sp["test_pos"]).isdisjoint(set(sp["test_neg"]))
    assert set(sp["train_pos"]).isdisjoint(set(sp["train_neg"]))

    # Subgroups strictly honor their endpoint rules!
    su = sp["subgroups"]["seen_unseen"]
    uu = sp["subgroups"]["unseen_unseen"]
    for u, v in su["pos"] + su["neg"]:
        assert (u in test_nodes) != (v in test_nodes)
    for u, v in uu["pos"] + uu["neg"]:
        assert u in test_nodes and v in test_nodes


def test_tiny_graph_raises_instead_of_invalid_fallback():
    tiny_ei = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    with pytest.raises(ValueError):
        node_disjoint_edge_split(3, tiny_ei, seed=42)


def test_agent_refuses_silent_kras_or_trametinib_fallback():
    orch = AsclepiaOrchestrator()
    r_gene = orch.run_query("Analyze a variant with unknown biology please")
    assert r_gene.get("status") == "INSUFFICIENT_EVIDENCE"
    assert r_gene["plan"]["gene"] is None

    r_drug = orch.run_query("Simulate an unknown inhibitor drug response")
    assert r_drug.get("status") == "INSUFFICIENT_EVIDENCE"
    assert r_drug["plan"]["drug"] is None


def test_dataset_registry_paths_are_portable():
    reg_path = ROOT / "data" / "registry" / "datasets.json"
    raw = json.loads(reg_path.read_text(encoding="utf-8"))
    for did, entry in raw.items():
        p = entry.get("path") or ""
        assert not p.startswith("C:\\"), f"Non-portable Windows path in {did}: {p}"
        assert "://" not in p or p.startswith("https://")
