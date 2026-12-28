"""Task-specific variant functional impact predictor (distinct from clinical significance)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score


CONSEQUENCE_SEVERITY_PRIOR: dict[str, float] = {
    "synonymous_variant": 0.05,
    "missense_variant": 0.45,
    "inframe_insertion": 0.55,
    "inframe_deletion": 0.55,
    "start_lost": 0.90,
    "stop_gained": 0.92,
    "stop_lost": 0.78,
    "frameshift_variant": 0.95,
}


def featurize_variant_effect(annotation: dict[str, Any], conservation_score: float = 0.5) -> np.ndarray:
    """Create a 5-feature numeric vector for functional impact modeling."""
    cons = annotation.get("consequence", "missense_variant")
    prior = CONSEQUENCE_SEVERITY_PRIOR.get(cons, 0.4)
    grantham_norm = min(float(annotation.get("grantham_distance", 0.0)) / 215.0, 1.0)
    is_truncating = 1.0 if cons in {"frameshift_variant", "stop_gained", "start_lost"} else 0.0
    rel_pos = float(annotation.get("codon_position", 1)) / max(float(annotation.get("wt_cds_length", 300)) / 3.0, 1.0)
    return np.array([prior, grantham_norm, is_truncating, float(conservation_score), 1.0 - min(rel_pos, 1.0)], dtype=np.float64)


class VariantImpactClassifier:
    """Calibrated logistic model predicting functional perturbation probability (NOT clinical pathogenicity)."""

    def __init__(self, *, seed: int = 42) -> None:
        self.model = LogisticRegression(random_state=seed, C=1.0)
        self._fitted = False

    def fit_evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        groups: np.ndarray | None = None,
        test_frac: float = 0.3,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Train and evaluate with optional group/gene-aware splitting to prevent leakage."""
        rng = np.random.default_rng(seed)
        if groups is not None:
            unique_g = np.unique(groups)
            perm_g = rng.permutation(unique_g)
            n_test_g = max(1, int(round(len(unique_g) * test_frac)))
            test_groups = set(perm_g[:n_test_g].tolist())
            test_mask = np.array([g in test_groups for g in groups], dtype=bool)
        else:
            idx = rng.permutation(len(y))
            n_test = max(2, int(round(len(y) * test_frac)))
            test_mask = np.zeros(len(y), dtype=bool)
            test_mask[idx[:n_test]] = True

        X_tr, y_tr = X[~test_mask], y[~test_mask]
        X_te, y_te = X[test_mask], y[test_mask]
        self.model.fit(X_tr, y_tr)
        self._fitted = True
        probs = self.model.predict_proba(X_te)[:, 1]
        # Simple Grantham-only baseline (feature index 1)
        base_probs = np.clip(X_te[:, 1], 0.0, 1.0)
        both = len(np.unique(y_te)) == 2
        return {
            "task_definition": "functional_impact_probability (distinct from clinical pathogenicity)",
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
            "roc_auc": round(float(roc_auc_score(y_te, probs)), 4) if both else 0.5,
            "brier_score": round(float(brier_score_loss(y_te, probs)), 4),
            "baseline_grantham_roc_auc": round(float(roc_auc_score(y_te, base_probs)), 4) if both else 0.5,
        }

    def predict_impact(self, annotation: dict[str, Any], conservation_score: float = 0.5) -> dict[str, Any]:
        feats = featurize_variant_effect(annotation, conservation_score)
        if self._fitted:
            prob = float(self.model.predict_proba(feats.reshape(1, -1))[0, 1])
            method = "logistic_regression_functional_impact"
        else:
            # Transparent interpretable scoring formula when no labeled training set is supplied
            z = -2.2 + 2.8 * feats[0] + 1.6 * feats[1] + 1.2 * feats[2] + 1.1 * feats[3]
            prob = float(1.0 / (1.0 + np.exp(-z)))
            method = "interpretable_prior_formula"
        return {
            "functional_impact_probability": round(prob, 4),
            "fitness_delta_proxy": round(-prob * 1.5, 4),
            "label_scope": "functional_impact_not_clinical_classification",
            "method": method,
        }
