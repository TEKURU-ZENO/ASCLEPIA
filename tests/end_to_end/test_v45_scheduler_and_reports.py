"""End-to-end tests for v4.5.0 Hybrid Compute Scheduler & HTML/MD/JSON Report Exporter."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.routes import platform_routes
from api.server import app
from core.execution.scheduler import detect_compute_capabilities, route_task
from core.platform.store import AsclepiaPlatformStore


def test_compute_scheduler_routing() -> None:
    caps = detect_compute_capabilities()
    assert caps["cpu_count"] >= 1
    assert route_task("fba", required_vram_gb=0.0)["selected_backend"] == "local_cpu"
    assert route_task("massive_af3", required_vram_gb=999.0)["selected_backend"] in {"local_cpu", "cloud_gpu"}


def test_experiment_report_export_html_md_json(tmp_path, monkeypatch) -> None:
    store = AsclepiaPlatformStore(db_path=tmp_path / "p.sqlite", artifact_dir=tmp_path / "arts")
    monkeypatch.setattr(platform_routes, "_platform_store", store)
    client = TestClient(app)
    r_c = client.get("/api/v1/compute/status?task_kind=esm2_llr&required_vram_gb=2.0")
    assert r_c.status_code == 200 and r_c.json()["selected_backend"] in {"local_gpu", "local_cpu", "cloud_gpu"}

    prj = client.post("/api/v1/projects", json={"name": "Export Test"}).json()
    exp = store.save_experiment(
        project_id=prj["project_id"],
        owner_id="local_researcher",
        workflow_type="flagship_1_variant_to_cell",
        title="KRAS G12D export test",
        params={"gene": "KRAS"},
        result={"supported_hop_count": 6},
        critic={"passed": True, "findings": []},
    )
    eid = exp["experiment_id"]
    md = client.get(f"/api/v1/experiments/{eid}/report?fmt=md").json()
    hm = client.get(f"/api/v1/experiments/{eid}/report?fmt=html").json()
    js = client.get(f"/api/v1/experiments/{eid}/report?fmt=json").json()
    assert md["format"] == "md" and "in_silico_only=True" in md["content"]
    assert hm["format"] == "html" and "<!doctype html>" in hm["content"]
    assert js["format"] == "json" and js["content"]["experiment_id"] == eid
