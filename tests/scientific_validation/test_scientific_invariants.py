"""Scientific validation tests covering biological invariants across all 7 engines and real data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from core.schemas.contracts import EngineInput
from engines.cellular_engine.advanced import (
    PathwayNeuralODE,
    load_bigg_json_model,
    solve_eflux_fba,
    synthetic_lethality_screen,
)
from engines.cellular_engine.metabolism import build_human_core_model, solve_fba
from engines.design_engine import BiologicalDesignEngine, developability_profile
from engines.genome_engine.regulatory import (
    DNASequenceTransformer,
    encode_dna_ids,
    scan_regulatory_features,
    simulate_evolutionary_trajectory,
)
from engines.integration_engine import IntegrationEngine
from engines.multiomics_engine import MultiOmicsEngine
from engines.tissue_engine.spatial import build_spatial_graph
from models.multimodal import CrossAttentionMultiOmics
from models.spatial import SpatialResidualSAGE
from training import expected_calibration_error, set_global_seed

ROOT = Path(__file__).resolve().parents[2]


def test_regulatory_scanner_and_dna_transformer():
    seq = "TATAAA" + "CGCG" * 40 + "GCCACCATGG" + "GT" + "ATCG" * 20 + "AG"
    reg = scan_regulatory_features(seq, window=120)
    assert reg["n_cpg_dinucleotides"] >= 40
    assert len(reg["cpg_islands"]) >= 1
    assert len(reg["tata_box_positions"]) >= 1
    assert len(reg["kozak_start_candidates"]) >= 1

    traj = simulate_evolutionary_trajectory(seq, steps=6, mutation_rate=0.05, seed=7)
    assert traj["trajectory"][0]["fitness_proxy"] == 1.0
    assert traj["trajectory"][-1]["divergence"] > 0.0

    set_global_seed(42)
    clf = DNASequenceTransformer(max_len=64)
    ids = torch.stack([encode_dna_ids(seq, 64), encode_dna_ids("A" * 64, 64)])
    logits = clf(ids)
    assert logits.shape == (2, 2)


def test_eflux_synthetic_lethality_neural_ode_and_bigg_loader():
    model = build_human_core_model()
    ef_full = solve_eflux_fba(model, {"HK1": 100.0, "HK2": 100.0, "G6PD": 100.0, "PDHA1": 100.0})
    ef_low = solve_eflux_fba(model, {"HK1": 2.0, "HK2": 2.0, "G6PD": 100.0, "PDHA1": 100.0}, max_bound_scale=10.0)
    assert ef_low["objective_value"] < ef_full["objective_value"]

    sl = synthetic_lethality_screen(model, ["HK1", "HK2", "PFKM", "PFKP", "LDHA"])
    pairs = {(p["gene_a"], p["gene_b"]) for p in sl["synthetic_lethal_pairs"]}
    assert ("HK1", "HK2") in pairs
    assert ("PFKM", "PFKP") in pairs

    node = PathwayNeuralODE(state_dim=5)
    roll = node.rollout(torch.ones((2, 5)), n_steps=10, dt=0.1)
    assert roll.shape == (2, 11, 5)

    bigg_path = ROOT / "data" / "raw" / "real_world" / "bigg_e_coli_core.json"
    if bigg_path.exists():
        ecoli = load_bigg_json_model(bigg_path)
        res = solve_fba(ecoli)
        assert abs(res["objective_value"] - 0.8739) < 0.001


def test_cross_attention_multiomics_and_missing_curve():
    dims = {"genomics": 10, "proteomics": 8, "transcriptomics": 12}
    ca = CrossAttentionMultiOmics(dims, d_model=16, nhead=4, latent_dim=6)
    xs = {k: torch.randn(4, d) for k, d in dims.items()}
    masks = {"genomics": torch.zeros(4), "proteomics": torch.ones(4), "transcriptomics": torch.ones(4)}
    z = ca(xs, masks)
    assert z.shape == (4, 6)

    out = MultiOmicsEngine().run(EngineInput(task="integrate", payload={"n_samples": 90, "epochs": 30}, seed=42))
    assert "nmi" in out.results["poe_vae"]
    assert len(out.results["poe_vae"]["missing_modality_curve"]) == 4


def test_spatial_delaunay_and_residual_sage():
    coords = np.array([[float(x), float(y)] for y in range(5) for x in range(5)])
    feats = np.random.default_rng(42).normal(size=(25, 8))
    data, edges = build_spatial_graph(coords, feats, method="delaunay")
    assert len(edges) > 25
    sage = SpatialResidualSAGE(8, 16, 3)
    logits = sage(data.x, data.edge_index)
    assert logits.shape == (25, 3)


def test_design_vae_generation_and_antibody_liabilities():
    prof = developability_profile("MKTVDGDSDPNATGNGNS")
    assert prof["isomerization_dg_ds_count"] == 2
    assert prof["clipping_dp_count"] == 1
    assert prof["n_glycosylation_motifs"] == 1
    assert prof["deamidation_ng_ns_count"] == 2

    out = BiologicalDesignEngine().run(
        EngineInput(
            task="vae_generate",
            payload={"seed_sequence": "MTEYKLVVVGAGGVGKSALTIQ", "n_candidates": 4, "epochs": 15},
            seed=42,
        )
    )
    assert out.in_silico_only is True
    assert len(out.results["candidates"]) == 4


def test_causal_counterfactual_and_ece():
    out = IntegrationEngine().run(EngineInput(task="mutation_to_phenotype", payload={"gene": "KRAS"}, seed=42))
    cf = out.results["causal_counterfactual"]
    assert cf["ate_erk_delta"] > 0.0
    assert expected_calibration_error(np.array([0, 1, 0, 1]), np.array([0.05, 0.95, 0.1, 0.9])) < 0.1
