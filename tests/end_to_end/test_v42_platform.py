"""End-to-end tests for ASCLEPIA v4.2.0 application foundation & unified research workspace."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.routes import platform_routes
from api.server import app
from core.platform.store import AsclepiaPlatformStore


def test_v42_auth_projects_isolation_and_research_lifecycle(tmp_path, monkeypatch) -> None:
    store = AsclepiaPlatformStore(db_path=tmp_path / "platform.sqlite", artifact_dir=tmp_path / "artifacts")
    monkeypatch.setattr(platform_routes, "_platform_store", store)
    client = TestClient(app)

    # 1. Auth register / login / bad password / me
    r1 = client.post("/api/v1/auth/register", json={"email": "alice@asclepia.bio", "password": "strongpassword", "display_name": "Alice"})
    assert r1.status_code == 200
    tok_a = r1.json()["token"]
    r2 = client.post("/api/v1/auth/register", json={"email": "bob@asclepia.bio", "password": "bobpassword", "display_name": "Bob"})
    assert r2.status_code == 200
    tok_b = r2.json()["token"]

    assert client.post("/api/v1/auth/login", json={"email": "alice@asclepia.bio", "password": "wrong"}).status_code == 401
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok_a}"}).json()["email"] == "alice@asclepia.bio"

    # 2. Project CRUD + owner isolation
    prj = client.post("/api/v1/projects", json={"name": "KRAS Mechanism Study", "tags": ["oncology"]}, headers={"Authorization": f"Bearer {tok_a}"}).json()
    pid = prj["project_id"]
    assert client.get(f"/api/v1/projects/{pid}", headers={"Authorization": f"Bearer {tok_b}"}).status_code == 404
    assert len(client.get("/api/v1/projects", headers={"Authorization": f"Bearer {tok_a}"}).json()["projects"]) == 1

    # 3. Research plan preview -> refuse unapproved -> execute approved -> critic & artifact SHA verified
    plan = client.post("/api/v1/research/plan", json={"question": "Analyze KRAS G12D consequence"}).json()
    assert plan["workflow_type"] == "flagship_1_variant_to_cell"
    assert plan["requires_user_approval"] is True

    r_unapp = client.post("/api/v1/research/execute", json={"question": "Analyze KRAS G12D consequence", "project_id": pid, "approved": False}, headers={"Authorization": f"Bearer {tok_a}"})
    assert r_unapp.status_code == 400

    r_exec = client.post("/api/v1/research/execute", json={"question": "Analyze KRAS G12D consequence", "project_id": pid, "approved": True}, headers={"Authorization": f"Bearer {tok_a}"})
    assert r_exec.status_code == 200
    body = r_exec.json()
    assert body["critic"]["passed"] is True
    exp = body["experiment"]
    assert exp["result"]["stopped_at_transition"] == "cell_to_tissue"

    # 4. Content-addressed artifact integrity check
    art = client.get(f"/api/v1/artifacts/{exp['artifact_id']}", headers={"Authorization": f"Bearer {tok_a}"}).json()
    assert art["integrity_ok"] is True
    assert art["sha256"] == exp["sha256"]
    assert client.get(f"/api/v1/artifacts/{exp['artifact_id']}", headers={"Authorization": f"Bearer {tok_b}"}).status_code == 404

    # 5. Cleanup
    assert client.delete(f"/api/v1/projects/{pid}", headers={"Authorization": f"Bearer {tok_a}"}).status_code == 200
