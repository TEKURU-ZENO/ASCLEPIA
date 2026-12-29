"""P5 (v4.0.0): Generalized multi-modal fusion with missing-modality masks, LOMO ablation & disagreement."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler


def fit_eval_lomo_fusion(
    modalities_train: dict[str, np.ndarray],
    modalities_test: dict[str, np.ndarray],
    target_train: np.ndarray,
    target_test: np.ndarray,
    *,
    alpha: float = 0.1,
    l1_ratio: float = 0.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate full fusion, leave-one-modality-out (LOMO) ΔR², and cross-modal disagreement."""
    names = sorted(k for k in modalities_train if k in modalities_test and modalities_train[k].size > 0)
    if not names:
        raise ValueError("No non-empty shared modalities provided.")

    def _fit_r2(keys: list[str]) -> tuple[float, np.ndarray]:
        Xtr = np.hstack([np.nan_to_num(modalities_train[k], nan=0.0) for k in keys])
        Xte = np.hstack([np.nan_to_num(modalities_test[k], nan=0.0) for k in keys])
        sc = StandardScaler().fit(Xtr)
        Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
        Ytr = target_train[:, None] if target_train.ndim == 1 else target_train
        Yte = target_test[:, None] if target_test.ndim == 1 else target_test
        preds = np.column_stack([
            ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=1500, random_state=seed).fit(Xtr_s, Ytr[:, j]).predict(Xte_s)
            for j in range(Ytr.shape[1])
        ])
        r2s = [float(r2_score(Yte[:, j], preds[:, j])) for j in range(Ytr.shape[1])]
        return float(np.mean(r2s)), preds

    full_r2, _ = _fit_r2(names)
    unimodal_preds: dict[str, np.ndarray] = {}
    unimodal_r2: dict[str, float] = {}
    lomo_delta: dict[str, float] = {}

    for k in names:
        ur2, up = _fit_r2([k])
        unimodal_r2[k] = round(ur2, 4)
        unimodal_preds[k] = up
        if len(names) > 1:
            rest = [m for m in names if m != k]
            rr2, _ = _fit_r2(rest)
            lomo_delta[k] = round(full_r2 - rr2, 4)  # Positive = modality k helps!

    # Cross-modal disagreement: mean pairwise std across unimodal predictions
    disagreement = 0.0
    if len(names) > 1:
        stack = np.stack([unimodal_preds[k] for k in names], axis=0)
        disagreement = float(np.mean(np.std(stack, axis=0)))

    return {
        "modalities": names,
        "full_fusion_mean_r2": round(full_r2, 4),
        "unimodal_mean_r2": unimodal_r2,
        "lomo_delta_r2": lomo_delta,
        "cross_modal_disagreement_std": round(disagreement, 4),
        "helpful_modalities": [k for k, d in lomo_delta.items() if d > 0.0],
        "in_silico_only": True,
        "experimentally_validated": False,
    }
