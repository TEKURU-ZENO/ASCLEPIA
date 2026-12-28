"""Reproducibility & provenance-lineage tests (P2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from core.evidence import enforce_non_promotion
from core.provenance.tracker import ProvenanceTracker
from core.schemas.contracts import EvidenceLevel, EvidenceRecord, ExecutionStatus
from core.validation import assert_disjoint_ids, assert_finite_array, assert_probability_bounds

ROOT = Path(__file__).resolve().parents[2]


def test_manifests_and_ledger_lineage():
    for name in ("datasets.yaml", "proteins.yaml", "genome.yaml", "cohorts.yaml"):
        p = ROOT / "data" / "manifests" / name
        assert p.exists(), f"Missing manifest {name}"
        loaded = yaml.safe_load(p.read_text(encoding="utf-8"))
        assert loaded["manifest_version"] == "1.0.0"

    ledger = ROOT / "research" / "results" / "benchmark_ledger.jsonl"
    rows = [json.loads(ln) for ln in ledger.read_text(encoding="utf-8").splitlines() if ln.strip()]
    statuses = {r["benchmark_id"]: r["status"] for r in rows}
    assert statuses["ppi_inductive_v21_old"] == "superseded_historical"
    assert statuses["ppi_inductive_remediated_v3"] == "current_verified"


def test_synthetic_non_promotion_policy():
    recs = [
        EvidenceRecord(source="unit_test", evidence_level=EvidenceLevel.EXPERIMENTAL, description="claim"),
        EvidenceRecord(source="db", evidence_level=EvidenceLevel.DATABASE_CURATED, description="curated"),
    ]
    downgraded = enforce_non_promotion(recs, uses_synthetic=True, uses_fixture=False)
    assert all(r.evidence_level == EvidenceLevel.HYPOTHESIS for r in downgraded)
    assert downgraded[0].metadata["downgraded_from"] == "experimental"


def test_validators_and_provenance_dag():
    assert_finite_array(np.array([0.0, 1.0, -2.5]))
    assert_probability_bounds(np.array([0.0, 0.5, 1.0]))
    assert_disjoint_ids(["A", "B"], ["C", "D"], "patient")
    pt = ProvenanceTracker()
    r1 = pt.record(step_name="load", engine_name="genome_engine", engine_version="0.3.0")
    r2 = pt.record(step_name="predict", engine_name="protein_engine", engine_version="0.2.0", parent_run_ids=[r1.run_id])
    assert [x.run_id for x in pt.lineage(r2.run_id)] == [r1.run_id, r2.run_id]
    assert ExecutionStatus.INSUFFICIENT_EVIDENCE.value == "INSUFFICIENT_EVIDENCE"
