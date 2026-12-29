"""Flagship 2 (v4.0.0) — Multi-Omics Tumor Microenvironment Pipeline (TCGA-BRCA / LUAD).

Combines real matched genomic (CNA), transcriptomic (mRNA), and proteomic (RPPA) cohorts
with leave-one-modality-out ablation and cross-modal disagreement diagnostics.
Clearly notes that histopathology slide niches remain an external dependency.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from engines.multiomics_engine.fusion_v4 import fit_eval_lomo_fusion

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "real_world"


def run_flagship_tme(*, cohort: str = "tcga_brca", test_frac: float = 0.25, seed: int = 42) -> dict[str, Any]:
    """Run Flagship 2 multi-omics TME integration & LOMO ablation on a real TCGA cohort."""
    fname = "tcga_brca_expanded_multiomics.json" if cohort.lower() in {"brca", "tcga_brca"} else "tcga_luad_expanded_multiomics.json"
    p = RAW / fname
    if not p.exists():
        return {"status": "unavailable_missing_cohort", "expected_file": fname, "in_silico_only": True}

    data = json.loads(p.read_text(encoding="utf-8"))
    cna = np.asarray(data["matrices"]["genomics"], dtype=np.float32)
    mrna = np.asarray(data["matrices"]["transcriptomics"], dtype=np.float32)
    rppa = np.asarray(data["matrices"]["proteomics"], dtype=np.float32)
    for arr in (cna, mrna, rppa):
        arr[~np.isfinite(arr)] = 0.0

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(rppa))
    cut = int(len(rppa) * test_frac)
    te, tr = perm[:cut], perm[cut:]

    lomo = fit_eval_lomo_fusion(
        {"cna": cna[tr], "mrna": mrna[tr]},
        {"cna": cna[te], "mrna": mrna[te]},
        rppa[tr],
        rppa[te],
        seed=seed,
    )
    return {
        "workflow_id": "flagship_2_multiomics_tme_v40",
        "cohort": cohort,
        "n_samples_train": int(len(tr)),
        "n_samples_test": int(len(te)),
        "n_rppa_proteins": int(rppa.shape[1]),
        "lomo_fusion": lomo,
        "limitations": [
            "Bulk TCGA cohort; spatial pathologist-annotated TME niches require external histology slides."
        ],
        "in_silico_only": True,
        "experimentally_validated": False,
        "clinical_use_permitted": False,
    }
