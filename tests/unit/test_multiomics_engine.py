"""Unit & validation tests for Phase 4 Multi-Omics Intelligence Engine."""

from __future__ import annotations

import numpy as np
import pytest

from core.exceptions.errors import DataValidationError
from core.schemas.contracts import EngineInput
from engines.multiomics_engine import MultiOmicsEngine
from engines.multiomics_engine.preprocessing import align_matched_modalities, normalize_modality


def test_refuses_unmatched_cohorts():
    with pytest.raises(DataValidationError):
        align_matched_modalities(
            {"genomics": ["A", "B"], "proteomics": ["C", "D"]},
            {"genomics": np.ones((2, 3)), "proteomics": np.ones((2, 3))},
        )


def test_modality_normalization_handles_nans():
    mat = np.array([[1.0, np.nan], [3.0, 2.0], [5.0, 4.0]], dtype=np.float32)
    norm, stats = normalize_modality(mat, "metabolomics")
    assert not np.isnan(norm).any()
    assert stats["method"] == "pareto_scaling"


def test_multiomics_integration_and_baselines():
    eng = MultiOmicsEngine()
    out = eng.run(EngineInput(task="integrate", payload={"n_samples": 120, "epochs": 80}, seed=42))
    res = out.results
    assert res["poe_vae"]["ari"] is not None
    assert res["poe_vae"]["ari"] >= 0.30
    assert res["poe_vae"]["ari_with_missing_modality"] >= 0.25
    assert all(v >= 0.4 for v in res["poe_vae"]["reconstruction_r2"].values())
    assert "unimodal_pca_ari" in res["baselines"]
    assert res["contrastive_retrieval"]["recall_at_5"] >= 0.4
    assert len(res["latent_projection_2d"]) == res["n_test"]
