"""End-to-end verification tests for ASCLEPIA v5.0.0 release features."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.server import app
from engines.protein_engine.calibrated_ppi import CalibratedPPIPredictor

client = TestClient(app)


def test_v50_crystal_pdb_structure_endpoint() -> None:
    r = client.get("/api/v1/protein/structure/KRAS")
    assert r.status_code == 200
    body = r.json()
    assert body["pdb_id"] == "4OBE"
    assert body["n_residues"] > 150
    assert {"chain", "resseq", "resname", "x", "y", "z", "bfactor"}.issubset(body["ca_atoms"][0].keys())
    assert client.get("/api/v1/protein/structure/NO_SUCH_GENE").status_code == 404


def test_v50_orchestrator_chains_designer_literature_and_critic() -> None:
    r = client.post("/api/agents/query", json={"query": "Analyze KRAS G12D variant consequence"})
    assert r.status_code == 200
    body = r.json()
    assert "experiment_design" in body
    assert body["experiment_design"]["statistical_power_plan"]["min_n_per_group"] >= 10
    assert "literature" in body
    assert body["literature"]["status"] == "offline_network_disabled"
    assert body["literature"]["papers"] == []
    assert body["critic_audit"]["passed"] is True


def test_v50_calibrated_ppi_optional_assay_param() -> None:
    pred = CalibratedPPIPredictor()
    res = pred.predict_pair("P04637", "Q00987", assay="BioPlex_293T_APMS")
    if res["status"] == "scored_calibrated_inductive_head":
        assert "assay_calibration" in res
        assert res["assay_calibration"]["assay"] == "BioPlex_293T_APMS"
        assert res["assay_calibration"]["calibrated"] is False
