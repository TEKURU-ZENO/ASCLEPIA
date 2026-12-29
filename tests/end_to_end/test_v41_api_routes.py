"""End-to-end API smoke tests for all v4.1.0 endpoints, critic integration, and hypothesis store."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.server import app

client = TestClient(app)


def test_v41_new_api_routes() -> None:
    r_ogtt4 = client.post("/api/simulation/ogtt", json={"payload": {"oral_glucose_dose_mg_dl": 120.0}})
    assert r_ogtt4.status_code == 200
    assert r_ogtt4.json()["results"]["model"] == "ogtt_four_state_gut_absorption_ode_v0.2"

    r_ogtt5 = client.post("/api/simulation/ogtt/v5", json={"payload": {"fasting_glucose_mg_dl": 115.0, "beta_cell_function": 0.6, "hepatic_egp_excess": 0.8}})
    assert r_ogtt5.status_code == 200
    assert r_ogtt5.json()["model"] == "ogtt_five_state_hepatic_beta_ode_v0.3"
    assert r_ogtt5.json()["clinical_use_permitted"] is False

    r_f1 = client.post("/api/simulation/flagship/variant-to-cell", json={"payload": {"gene": "KRAS", "cds_pos": 35, "ref": "G", "alt": "A"}})
    assert r_f1.status_code == 200
    assert r_f1.json()["results"]["stopped_at_transition"] == "cell_to_tissue"

    r_tme = client.post("/api/simulation/flagship/tme", json={"payload": {"cohort": "tcga_brca"}})
    assert r_tme.status_code == 200
    assert r_tme.json()["workflow_id"] == "flagship_2_multiomics_tme_v40"

    r_pw = client.post("/api/cellular/pathway", json={"payload": {"pathway": "p53"}})
    assert r_pw.status_code == 200
    assert r_pw.json()["pathway"] == "p53_MDM2_p21"

    wt = "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRK"
    r_des = client.post("/api/design/multi-objective", json={"payload": {"wt_sequence": wt, "candidates": [{"name": "wt", "sequence": wt}]}})
    assert r_des.status_code == 200
    assert r_des.json()["evaluators"][0]["control_type"] == "wt_reference"

    r_crit = client.post("/api/critic/audit", json={"clinical_use_permitted": True})
    assert r_crit.status_code == 200
    assert r_crit.json()["passed"] is False

    r_ag = client.post("/api/agents/query", json={"query": "Analyze KRAS G12D variant"})
    assert r_ag.status_code == 200
    assert "critic_audit" in r_ag.json()

    r_hs = client.post("/api/hypotheses", json={"hypothesis_id": "test_h_v41", "statement": "KRAS G12D increases MAPK/ERK signaling.", "status": "supported_in_silico"})
    assert r_hs.status_code == 200
    r_hl = client.get("/api/hypotheses")
    assert r_hl.status_code == 200
    assert any(h["hypothesis_id"] == "test_h_v41" for h in r_hl.json()["hypotheses"])
