"""Phase 7: Reusable ESMFold structural confidence evaluator adapter (cache-first, zero fabrication)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_CACHE = Path(__file__).resolve().parents[2] / "data" / "raw" / "real_world" / "esmfold_design_plddt.json"


class ESMFoldEvaluator:
    """Evaluates candidate sequences using cached or live ESMFold pLDDT predictions.

    Never fabricates structural confidence scores when neither cache nor ESMFold weights exist.
    """

    def __init__(self, cache_path: str | Path = DEFAULT_CACHE) -> None:
        self.cache_path = Path(cache_path)
        self._lookup: dict[str, dict[str, Any]] = {}
        if self.cache_path.exists():
            try:
                data = json.loads(self.cache_path.read_text(encoding="utf-8"))
                for c in data.get("candidates", []):
                    seq = str(c.get("sequence", "")).upper()
                    if seq:
                        self._lookup[seq] = {"mean_plddt": float(c["mean_plddt"]), "model": data.get("model", "facebook/esmfold_v1"), "name": c.get("name")}
            except Exception:
                self._lookup = {}

    def evaluate_sequence(self, sequence: str) -> dict[str, Any]:
        seq = sequence.strip().upper()
        hit = self._lookup.get(seq)
        if hit:
            return {
                "status": "cached_esmfold_prediction",
                "mean_plddt": hit["mean_plddt"],
                "model": hit["model"],
                "in_silico_only": True,
                "experimentally_validated": False,
            }
        return {
            "status": "unavailable_requires_gpu_esmfold_weights",
            "mean_plddt": None,
            "model": "facebook/esmfold_v1",
            "in_silico_only": True,
            "experimentally_validated": False,
        }
