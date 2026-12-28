"""Task-specific cellular perturbation response regressor."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score


class PerturbationResponseModel:
    """Ridge regression baseline predicting post-perturbation cellular state deltas."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.model = Ridge(alpha=alpha)
        self._fitted = False

    def fit_evaluate(
        self,
        X_perturbation: np.ndarray,
        Y_response: np.ndarray,
        *,
        test_frac: float = 0.25,
        seed: int = 42,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(X_perturbation))
        n_test = max(2, int(round(len(idx) * test_frac)))
        te, tr = idx[:n_test], idx[n_test:]
        self.model.fit(X_perturbation[tr], Y_response[tr])
        self._fitted = True
        preds = self.model.predict(X_perturbation[te])
        # Mean baseline
        mean_pred = np.broadcast_to(Y_response[tr].mean(axis=0), Y_response[te].shape)
        return {
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "r2_score": round(float(r2_score(Y_response[te], preds)), 4),
            "baseline_mean_r2": round(float(r2_score(Y_response[te], mean_pred)), 4),
            "mae": round(float(np.mean(np.abs(Y_response[te] - preds))), 4),
        }
