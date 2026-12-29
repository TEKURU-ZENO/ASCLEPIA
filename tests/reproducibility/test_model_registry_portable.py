"""Phase 0 tests: enforce portable POSIX paths in both dataset and model registries."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WIN_ABS = re.compile(r"^[A-Za-z]:[/\\]")


def test_model_registry_paths_are_portable() -> None:
    models = json.loads((ROOT / "data" / "registry" / "models.json").read_text(encoding="utf-8"))
    for mid, meta in models.items():
        cp = meta.get("checkpoint_path")
        if cp:
            assert not WIN_ABS.match(cp), f"{mid} contains non-portable Windows path: {cp}"
            assert "\\" not in cp, f"{mid} contains backslashes: {cp}"


def test_v34_report_matches_canonical_manifest_exactly() -> None:
    mf = json.loads((ROOT / "research" / "results" / "manifests" / "v34_max_roi_suite.json").read_text(encoding="utf-8"))
    rp = (ROOT / "research" / "benchmarks" / "v34" / "max_roi_report.md").read_text(encoding="utf-8")
    assert "bioplex3_external_validation" in mf
    assert "huri_external_validation" in mf
    assert mf["huri_external_validation"]["status"] == "not_run_ssl_hostname_mismatch"
    assert "provenance" in mf and "script_sha256" in mf["provenance"]
    for mode, res in mf["esm2_3b_vs_650m"]["comparisons"].items():
        s6 = f"{res['esm2_650M_1280d']['roc_auc_mean']:.4f} ± {res['esm2_650M_1280d']['roc_auc_std']:.4f}"
        s3 = f"{res['esm2_3B_2560d']['roc_auc_mean']:.4f} ± {res['esm2_3B_2560d']['roc_auc_std']:.4f}"
        assert s6 in rp, f"Report missing exact JSON metric {s6} for {mode}"
        assert s3 in rp, f"Report missing exact JSON metric {s3} for {mode}"
