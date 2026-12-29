"""P2 (v4.0.0): Assay-aware PPI calibration adapter.

Separates underlying functional/physical interaction scores from assay-specific
observation probability using independent per-assay Platt/temperature scalers.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression


class AssayAwarePPICalibrator:
    """Fits independent logistic calibrators for STRING vs BioPlex AP-MS assays."""

    KNOWN_ASSAYS = ("STRING_functional", "STRING_physical", "BioPlex_293T_APMS", "BioPlex_HCT116_APMS")

    def __init__(self) -> None:
        self._scalers: dict[str, LogisticRegression] = {}
        self._meta: dict[str, dict[str, float]] = {}

    def fit_assay(self, assay_name: str, raw_logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
        x = np.asarray(raw_logits, dtype=np.float64).reshape(-1, 1)
        y = np.asarray(labels, dtype=np.int32)
        lr = LogisticRegression(C=10.0, max_iter=200)
        lr.fit(x, y)
        self._scalers[assay_name] = lr
        stats = {
            "coef": round(float(lr.coef_[0, 0]), 4),
            "intercept": round(float(lr.intercept_[0]), 4),
            "n_samples": float(len(y)),
            "positive_rate": round(float(np.mean(y)), 4),
        }
        self._meta[assay_name] = stats
        return stats

    def predict_probability(self, assay_name: str, raw_logit: float) -> dict[str, Any]:
        if assay_name not in self._scalers:
            prob = float(1.0 / (1.0 + np.exp(-np.clip(raw_logit, -20.0, 20.0))))
            return {
                "assay": assay_name,
                "calibrated": False,
                "probability": round(prob, 5),
                "warning": f"No assay-specific calibrator fitted for '{assay_name}'; returned uncalibrated sigmoid.",
            }
        prob = float(self._scalers[assay_name].predict_proba(np.array([[raw_logit]], dtype=np.float64))[0, 1])
        return {
            "assay": assay_name,
            "calibrated": True,
            "probability": round(prob, 5),
            "calibrator_params": self._meta[assay_name],
        }
