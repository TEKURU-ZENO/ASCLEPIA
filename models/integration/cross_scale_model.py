"""Cross-scale integration predictor comparing independent vs fused multi-scale features."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score


class CrossScalePredictor:
    """Evaluates whether integrating genome + protein + cellular features beats single-scale baselines."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha

    def compare_independent_vs_integrated(
        self,
        scale_features: dict[str, np.ndarray],
        target: np.ndarray,
        *,
        test_frac: float = 0.3,
        seed: int = 42,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        n = len(target)
        perm = rng.permutation(n)
        n_test = max(10, int(round(n * test_frac)))
        te, tr = perm[:n_test], perm[n_test:]

        single_scale_r2: dict[str, float] = {}
        for scale_name, X in sorted(scale_features.items()):
            model = Ridge(alpha=self.alpha).fit(X[tr], target[tr])
            pred = model.predict(X[te])
            single_scale_r2[scale_name] = round(float(r2_score(target[te], pred)), 4)

        X_all = np.hstack([scale_features[k] for k in sorted(scale_features.keys())])
        int_model = Ridge(alpha=self.alpha).fit(X_all[tr], target[tr])
        int_pred = int_model.predict(X_all[te])
        int_r2 = round(float(r2_score(target[te], int_pred)), 4)
        best_single = max(single_scale_r2.values()) if single_scale_r2 else 0.0

        return {
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "single_scale_r2": single_scale_r2,
            "best_single_scale_r2": best_single,
            "integrated_r2": int_r2,
            "integration_gain_r2": round(int_r2 - best_single, 4),
        }
