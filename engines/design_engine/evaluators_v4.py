"""P7 (v4.0.0): Multi-objective Biological Design Evaluator exposing individual trade-offs.

Preserves separate scores per evaluator (never collapsing everything into one opaque number)
and compares designed candidates against WT and scrambled negative controls.
"""

from __future__ import annotations

from typing import Any

from engines.design_engine.esmfold_adapter import ESMFoldEvaluator
from engines.protein_engine.sequences import AA_CHARGE_PH74, KD_HYDROPATHY, validate_sequence


def evaluate_design_multi_objective(
    candidates: list[dict[str, str]],
    *,
    wt_sequence: str,
    esmfold_evaluator: ESMFoldEvaluator | None = None,
) -> dict[str, Any]:
    """Evaluate candidate sequences across independent sequence, biophysical, novelty & structure metrics."""
    wt = wt_sequence.strip().upper()
    fold_eval = esmfold_evaluator or ESMFoldEvaluator()
    rows: list[dict[str, Any]] = []
    for item in candidates:
        name = item.get("name", "candidate")
        seq = item["sequence"].strip().upper()
        qc = validate_sequence(seq)
        # Identity / novelty relative to WT
        n_cmp = min(len(seq), len(wt))
        n_same = sum(a == b for a, b in zip(seq[:n_cmp], wt[:n_cmp]))
        seq_id = n_same / max(len(wt), 1)
        novelty = 1.0 - seq_id
        # Individual biophysical metrics
        mean_hydro = sum(KD_HYDROPATHY.get(a, 0.0) for a in seq) / max(len(seq), 1)
        net_charge = sum(AA_CHARGE_PH74.get(a, 0.0) for a in seq)
        # Simple aggregation risk proxy: fraction of 5-mer windows with mean hydropathy > 1.8
        n_win = max(1, len(seq) - 4)
        agg_hits = sum(1 for i in range(n_win) if sum(KD_HYDROPATHY.get(a, 0.0) for a in seq[i : i + 5]) / 5.0 > 1.8)
        fold = fold_eval.evaluate_sequence(seq)
        rows.append(
            {
                "name": name,
                "length": len(seq),
                "sequence_identity_to_wt": round(seq_id, 4),
                "novelty_fraction": round(novelty, 4),
                "mean_hydropathy": round(mean_hydro, 3),
                "net_charge_ph74": round(net_charge, 2),
                "aggregation_patch_fraction": round(agg_hits / n_win, 4),
                "esmfold_status": fold["status"],
                "esmfold_mean_plddt": fold["mean_plddt"],
                "qc_valid": bool(qc.get("is_valid", True)),
                "control_type": "wt_reference" if seq == wt else ("random_negative" if "random" in name.lower() else "designed"),
            }
        )
    return {
        "n_candidates": len(rows),
        "evaluators": rows,
        "tradeoff_note": "Individual evaluator outputs are preserved; no single composite scalar replaces experimental testing.",
        "in_silico_only": True,
        "experimentally_validated": False,
    }
