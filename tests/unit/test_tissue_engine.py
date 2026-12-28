"""Unit & scientific validation tests for Phase 5 Spatial Tissue Modeling Engine."""

from __future__ import annotations

import numpy as np

from core.schemas.contracts import EngineInput
from engines.tissue_engine import SpatialTissueEngine
from engines.tissue_engine.spatial import build_spatial_graph, compute_morans_i


def test_morans_i_detects_spatial_structure():
    coords = np.array([[float(x), float(y)] for y in range(6) for x in range(6)])
    structured = coords[:, 0]  # smooth left-to-right gradient
    rng = np.random.default_rng(0)
    random_vals = rng.normal(size=36)
    _, edges = build_spatial_graph(coords, np.zeros((36, 1)), k_neighbors=4)
    assert compute_morans_i(structured, edges) > 0.6
    assert abs(compute_morans_i(random_vals, edges)) < 0.35


def test_spatial_tissue_engine_gcn_and_lr():
    eng = SpatialTissueEngine()
    out = eng.run(EngineInput(task="analyze", payload={"grid_size": 10, "epochs": 60}, seed=42))
    res = out.results
    assert res["n_spots"] == 100
    assert res["spatial_gcn_test_accuracy"] >= 0.75
    assert res["non_spatial_mlp_test_accuracy"] >= 0.75
    assert "spatial_gain" in res
    assert len(res["ligand_receptor_interactions"]) >= 3
    assert len(res["top_morans_i_genes"]) == 8
    assert res["neighborhood_enrichment"]["zscore_matrix"]
