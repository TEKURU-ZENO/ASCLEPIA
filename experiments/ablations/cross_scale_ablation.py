"""Cross-scale ablation experiment comparing independent single-scale vs integrated predictors."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.integration import CrossScalePredictor


def run_ablation(seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = 160
    genome = rng.normal(size=(n, 6))
    protein = rng.normal(size=(n, 6))
    cellular = rng.normal(size=(n, 6))
    y = (
        1.1 * genome[:, 0]
        + 0.9 * protein[:, 1]
        + 1.3 * cellular[:, 2]
        + 0.55 * genome[:, 0] * protein[:, 1]
        + 0.45 * protein[:, 1] * cellular[:, 2]
        + rng.normal(scale=0.35, size=n)
    )
    pred = CrossScalePredictor(alpha=1.0)
    full = pred.compare_independent_vs_integrated({"genome": genome, "protein": protein, "cellular": cellular}, y, seed=seed)
    no_genome = pred.compare_independent_vs_integrated({"protein": protein, "cellular": cellular}, y, seed=seed)
    no_protein = pred.compare_independent_vs_integrated({"genome": genome, "cellular": cellular}, y, seed=seed)
    no_cellular = pred.compare_independent_vs_integrated({"genome": genome, "protein": protein}, y, seed=seed)
    out = {
        "seed": seed,
        "full_3scale": full,
        "drop_genome": no_genome["integrated_r2"],
        "drop_protein": no_protein["integrated_r2"],
        "drop_cellular": no_cellular["integrated_r2"],
    }
    dest = ROOT / "experiments" / "results" / "cross_scale_ablation.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(run_ablation(), indent=2))
