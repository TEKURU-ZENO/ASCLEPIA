"""End-to-end validation covering Scenarios A-E and every FastAPI REST endpoint."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from api.server import app

client = TestClient(app)


def test_health_and_engines_and_kg():
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["engines_loaded"] == 7

    engs = client.get("/api/engines").json()["engines"]
    names = {e["name"] for e in engs}
    assert {
        "genome_engine",
        "protein_engine",
        "cellular_engine",
        "multiomics_engine",
        "tissue_engine",
        "design_engine",
        "integration_engine",
    }.issubset(names)

    sub = client.get("/api/kg/subgraph?center_id=GENE:KRAS&depth=1")
    assert sub.status_code == 200
    assert len(sub.json()["nodes"]) >= 3


def test_scenario_a_mutation_analysis_and_caching():
    body = {"task": "mutation_to_phenotype", "payload": {"gene": "KRAS", "cds_pos": 35, "ref": "G", "alt": "A"}, "seed": 42}
    r1 = client.post("/api/simulation/run", json=body)
    assert r1.status_code == 200
    assert r1.json()["cached"] is False
    assert r1.json()["results"]["variant_summary"] == "KRAS c.35G>A (p.G12D)"

    r2 = client.post("/api/simulation/run", json=body)
    assert r2.status_code == 200
    assert r2.json()["cached"] is True


def test_scenario_b_cellular_perturbation():
    r = client.post("/api/cellular/simulate", json={"task": "gene_knockout", "payload": {"knockout_genes": ["HK1", "HK2"]}})
    assert r.status_code == 200
    assert r.json()["results"]["essential_under_model"] is True


def test_scenario_c_spatial_tissue():
    r = client.post("/api/tissue/analyze", json={"task": "analyze", "payload": {"grid_size": 8, "epochs": 35}})
    assert r.status_code == 200
    assert r.json()["results"]["n_spots"] == 64


def test_scenario_d_multiomics():
    r = client.post("/api/omics/integrate", json={"task": "integrate", "payload": {"n_samples": 90, "epochs": 35}})
    assert r.status_code == 200
    assert "poe_vae" in r.json()["results"]


def test_scenario_e_biological_design():
    r = client.post(
        "/api/design/evaluate",
        json={"task": "generate_candidates", "payload": {"preserved_motif": "GAGGVGKS", "n_candidates": 4, "generations": 5}},
    )
    assert r.status_code == 200
    assert r.json()["in_silico_only"] is True
    assert r.json()["experimentally_validated"] is False


def test_genome_protein_agents_and_async_jobs():
    g = client.post("/api/genome/analyze", json={"task": "annotate_variant", "payload": {"gene": "TP53"}})
    assert g.status_code == 200

    p = client.post("/api/protein/analyze", json={"task": "mutation_effect", "payload": {"protein_id": "P01116", "position": 12, "alt_aa": "D"}})
    assert p.status_code == 200

    ag = client.post("/api/agents/query", json={"query": "Simulate trametinib drug effect on MAPK"})
    assert ag.status_code == 200
    assert ag.json()["intent"] == "drug_simulation"

    job = client.post("/api/jobs/simulation", json={"task": "mutation_to_phenotype", "payload": {"gene": "KRAS"}})
    assert job.status_code == 200
    jid = job.json()["job_id"]
    status = "queued"
    for _ in range(30):
        jr = client.get(f"/api/jobs/{jid}")
        assert jr.status_code == 200
        status = jr.json()["status"]
        if status in {"completed", "failed"}:
            break
        time.sleep(0.1)
    assert status == "completed"


def test_optional_api_key_auth(monkeypatch):
    monkeypatch.setenv("ASCLEPIA_API_KEY", "secret-token")
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/engines").status_code == 401
    assert client.get("/api/engines", headers={"X-API-Key": "secret-token"}).status_code == 200
