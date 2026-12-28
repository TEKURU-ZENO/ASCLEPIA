"""Multi-omics normalization, identifier harmonization, and strict sample alignment."""

from __future__ import annotations

from typing import Any

import numpy as np

from core.exceptions.errors import DataValidationError


def normalize_modality(X: np.ndarray, modality: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply modality-appropriate normalization and return (normalized_matrix, stats)."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 2:
        raise DataValidationError(f"Modality '{modality}' must be a 2D array (samples x features).")
    # Replace NaNs with column means prior to scaling
    col_means = np.nanmean(arr, axis=0)
    col_means = np.where(np.isnan(col_means), 0.0, col_means)
    nan_mask = np.isnan(arr)
    if np.any(nan_mask):
        arr = arr.copy()
        arr[nan_mask] = np.take(col_means, np.where(nan_mask)[1])

    mod = modality.lower()
    if mod == "transcriptomics":
        # Shift non-negative if raw counts, then log1p library-size norm + z-score
        if float(arr.min()) >= 0.0:
            lib = np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
            arr = np.log1p(arr / lib * 1e4)
        mu = arr.mean(axis=0, keepdims=True)
        sd = arr.std(axis=0, keepdims=True) + 1e-6
        norm = (arr - mu) / sd
        method = "log1p_libsize_zscore"
    elif mod == "metabolomics":
        # Pareto scaling: divide by sqrt(std) to preserve fold-change signal
        mu = arr.mean(axis=0, keepdims=True)
        sd = np.sqrt(arr.std(axis=0, keepdims=True) + 1e-6)
        norm = (arr - mu) / sd
        method = "pareto_scaling"
    else:
        mu = arr.mean(axis=0, keepdims=True)
        sd = arr.std(axis=0, keepdims=True) + 1e-6
        norm = (arr - mu) / sd
        method = "zscore"

    return norm.astype(np.float32), {"method": method, "n_samples": int(arr.shape[0]), "n_features": int(arr.shape[1])}


def align_matched_modalities(
    sample_ids_by_modality: dict[str, list[str]],
    matrices_by_modality: dict[str, np.ndarray],
    *,
    allow_missing_modalities: bool = True,
) -> tuple[list[str], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Align multi-omics matrices strictly by shared sample IDs.

    Returns (ordered_sample_ids, aligned_matrices, availability_masks).
    Raises DataValidationError when cohorts share no matched samples.
    """
    modalities = sorted(matrices_by_modality.keys())
    if len(modalities) < 2:
        raise DataValidationError("At least two modalities are required for multi-omics integration.")

    sets = [set(sample_ids_by_modality[m]) for m in modalities]
    if allow_missing_modalities:
        shared = sorted(set.union(*sets))
        # Ensure meaningful matched overlap exists (never fuse completely disjoint cohorts!)
        n_overlap = len(set.intersection(*sets))
        if n_overlap == 0:
            raise DataValidationError(
                "No matched samples overlap across all modalities; refusing to fuse unrelated cohorts."
            )
    else:
        shared = sorted(set.intersection(*sets))
        if not shared:
            raise DataValidationError("No matched samples overlap across all modalities.")

    aligned: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    for m in modalities:
        idx_map = {sid: i for i, sid in enumerate(sample_ids_by_modality[m])}
        mat = np.asarray(matrices_by_modality[m], dtype=np.float32)
        out = np.zeros((len(shared), mat.shape[1]), dtype=np.float32)
        mask = np.zeros(len(shared), dtype=np.float32)
        for row_i, sid in enumerate(shared):
            if sid in idx_map:
                out[row_i] = mat[idx_map[sid]]
                mask[row_i] = 1.0
        aligned[m] = out
        masks[m] = mask
    return shared, aligned, masks


def generate_synthetic_multiomics_cohort(
    *, n_samples: int = 120, n_subtypes: int = 3, seed: int = 42
) -> dict[str, Any]:
    """Generate a clearly labeled synthetic matched multi-omics cohort for offline benchmarking."""
    rng = np.random.default_rng(seed)
    dims = {"genomics": 24, "transcriptomics": 32, "proteomics": 20, "metabolomics": 16}
    labels = np.array([i % n_subtypes for i in range(n_samples)], dtype=np.int64)
    sample_ids = [f"SAMPLE_{i:03d}" for i in range(n_samples)]
    # Shared biological latent factors drive all four modalities
    latent_dim = 4
    centers = rng.normal(0.0, 2.2, size=(n_subtypes, latent_dim))
    z_true = centers[labels] + rng.normal(0.0, 0.55, size=(n_samples, latent_dim))

    matrices: dict[str, np.ndarray] = {}
    for mod, d in dims.items():
        W = rng.normal(0.0, 0.7, size=(latent_dim, d))
        signal = z_true @ W + rng.normal(0.0, 0.7, size=(n_samples, d))
        if mod == "transcriptomics":
            signal = np.exp(np.clip(signal * 0.5 + 2.0, -2.0, 6.0))
        matrices[mod] = signal.astype(np.float32)

    return {
        "dataset_id": "asclepia_synthetic_multiomics_v0.5",
        "is_synthetic": True,
        "sample_ids": sample_ids,
        "sample_ids_by_modality": {m: list(sample_ids) for m in dims},
        "matrices": matrices,
        "labels": labels.tolist(),
    }
