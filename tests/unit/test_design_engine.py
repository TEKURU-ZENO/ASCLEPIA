"""Unit & safety tests for Phase 6 Biological Design Engine."""

from __future__ import annotations

import torch

from core.schemas.contracts import EngineInput
from engines.design_engine import BiologicalDesignEngine, developability_profile
from models.generative.seq_vae import ProteinSequenceVAE, encode_sequence_onehot


def test_design_engine_preserves_motif_and_safety_flags():
    eng = BiologicalDesignEngine()
    out = eng.run(
        EngineInput(
            task="generate_candidates",
            payload={
                "seed_sequence": "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSY",
                "preserved_motif": "GAGGVGKS",
                "n_candidates": 5,
                "generations": 8,
            },
            seed=42,
        )
    )
    assert out.in_silico_only is True
    assert out.experimentally_validated is False
    assert "IN-SILICO RESEARCH ONLY" in out.results["oversight_notice"]
    cands = out.results["candidates"]
    assert len(cands) == 5
    for c in cands:
        assert "GAGGVGKS" in c["sequence"]
        assert c["motif_preserved"] is True
        assert c["experimentally_validated"] is False
    assert out.results["mean_novelty"] > 0.0
    assert out.results["pairwise_diversity"] > 0.0


def test_sequence_vae_forward_and_sample():
    seq = "MTEYKLVVVGAGGVGK"
    x = encode_sequence_onehot(seq, 16).unsqueeze(0)
    vae = ProteinSequenceVAE(seq_len=16, hidden_dim=32, latent_dim=8)
    logits, mu, logvar = vae(x)
    assert logits.shape == (1, 16 * 20)
    assert mu.shape == (1, 8)
    samples = vae.sample(n_samples=3, seed=7)
    assert len(samples) == 3 and all(len(s) == 16 for s in samples)
    assert developability_profile(seq)["developability_score"] > 0.5
