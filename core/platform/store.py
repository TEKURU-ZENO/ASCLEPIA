"""ASCLEPIA v4.2.0 — Application Platform Relational Store (SQLite, PostgreSQL-ready schema).

Provides:
- Salted PBKDF2-HMAC-SHA256 user authentication & bearer session tokens (stdlib only)
- Isolated Projects CRUD (owner-scoped)
- Project-linked Experiments with full provenance & metrics
- Immutable content-addressed Artifacts with SHA-256 verification
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_password(password: str, salt: bytes | None = None) -> str:
    s = salt or secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), s, 100_000)
    return f"{s.hex()}:{dk.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, dk_hex = stored.split(":", 1)
        s = bytes.fromhex(salt_hex)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), s, 100_000)
        return hmac.compare_digest(dk.hex(), dk_hex)
    except Exception:
        return False


class AsclepiaPlatformStore:
    """SQLite-backed relational application store for users, projects, experiments & artifacts."""

    def __init__(self, db_path: str | Path = "experiments/platform.sqlite", artifact_dir: str | Path = "data/cache/artifacts") -> None:
        self.db_path = Path(db_path)
        self.artifact_dir = Path(artifact_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    email TEXT UNIQUE NOT NULL,
                    display_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'researcher',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS projects (
                    project_id TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    workflow_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    critic_json TEXT NOT NULL,
                    artifact_id TEXT,
                    sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS artifacts (
                    artifact_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    storage_relpath TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.commit()

    # --- Auth ---
    def register_user(self, email: str, password: str, display_name: str = "") -> dict[str, Any]:
        em = email.strip().lower()
        if not em or len(password) < 6:
            raise ValueError("Valid email and password (min 6 chars) are required.")
        uid = f"usr_{uuid4().hex[:10]}"
        ts = _now()
        pw_hash = _hash_password(password)
        with self._connect() as conn:
            try:
                conn.execute(
                    "INSERT INTO users (user_id, email, display_name, password_hash, role, created_at) VALUES (?, ?, ?, ?, 'researcher', ?)",
                    (uid, em, display_name.strip() or em.split("@")[0], pw_hash, ts),
                )
                conn.commit()
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"Email already registered: {em}") from exc
        token = self._create_session(uid)
        return {"user_id": uid, "email": em, "display_name": display_name.strip() or em.split("@")[0], "role": "researcher", "token": token}

    def login_user(self, email: str, password: str) -> dict[str, Any]:
        em = email.strip().lower()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE email=?", (em,)).fetchone()
        if not row or not _verify_password(password, row["password_hash"]):
            raise ValueError("Invalid email or password.")
        token = self._create_session(row["user_id"])
        return {"user_id": row["user_id"], "email": row["email"], "display_name": row["display_name"], "role": row["role"], "token": token}

    def _create_session(self, user_id: str) -> str:
        tok = secrets.token_urlsafe(24)
        with self._connect() as conn:
            conn.execute("INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)", (tok, user_id, _now()))
            conn.commit()
        return tok

    def get_user_by_token(self, token: str) -> dict[str, Any] | None:
        if not token:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT u.user_id, u.email, u.display_name, u.role, u.created_at FROM sessions s JOIN users u ON s.user_id = u.user_id WHERE s.token=?",
                (token,),
            ).fetchone()
        return dict(row) if row else None

    # --- Projects ---
    def create_project(self, owner_id: str, name: str, description: str = "", tags: list[str] | None = None) -> dict[str, Any]:
        pid = f"prj_{uuid4().hex[:10]}"
        ts = _now()
        t_list = list(tags or [])
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO projects (project_id, owner_id, name, description, tags_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (pid, owner_id, name.strip(), description.strip(), json.dumps(t_list), ts, ts),
            )
            conn.commit()
        return {"project_id": pid, "owner_id": owner_id, "name": name.strip(), "description": description.strip(), "tags": t_list, "created_at": ts, "updated_at": ts}

    def list_projects(self, owner_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM projects WHERE owner_id=? ORDER BY updated_at DESC", (owner_id,)).fetchall()
        return [{**dict(r), "tags": json.loads(r["tags_json"])} for r in rows]

    def get_project(self, project_id: str, owner_id: str | None = None) -> dict[str, Any] | None:
        with self._connect() as conn:
            if owner_id is not None:
                row = conn.execute("SELECT * FROM projects WHERE project_id=? AND owner_id=?", (project_id, owner_id)).fetchone()
            else:
                row = conn.execute("SELECT * FROM projects WHERE project_id=?", (project_id,)).fetchone()
        return {**dict(row), "tags": json.loads(row["tags_json"])} if row else None

    def delete_project(self, project_id: str, owner_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM projects WHERE project_id=? AND owner_id=?", (project_id, owner_id))
            conn.commit()
            return cur.rowcount > 0

    # --- Artifacts (immutable content-addressed) ---
    def save_artifact(self, project_id: str, owner_id: str, name: str, content: bytes, media_type: str = "application/json") -> dict[str, Any]:
        sha = hashlib.sha256(content).hexdigest()
        aid = f"art_{sha[:16]}"
        rel = f"{aid}.bin"
        dest = self.artifact_dir / rel
        if not dest.exists():
            dest.write_bytes(content)
        ts = _now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO artifacts (artifact_id, project_id, owner_id, name, media_type, size_bytes, sha256, storage_relpath, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (aid, project_id, owner_id, name, media_type, len(content), sha, rel, ts),
            )
            conn.commit()
        return {"artifact_id": aid, "project_id": project_id, "owner_id": owner_id, "name": name, "media_type": media_type, "size_bytes": len(content), "sha256": sha, "created_at": ts}

    def list_artifacts(self, project_id: str, owner_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if owner_id is not None:
                rows = conn.execute("SELECT * FROM artifacts WHERE project_id=? AND owner_id=? ORDER BY created_at DESC", (project_id, owner_id)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM artifacts WHERE project_id=? ORDER BY created_at DESC", (project_id,)).fetchall()
        return [dict(r) for r in rows]

    def get_artifact(self, artifact_id: str, owner_id: str | None = None) -> dict[str, Any] | None:
        with self._connect() as conn:
            if owner_id is not None:
                row = conn.execute("SELECT * FROM artifacts WHERE artifact_id=? AND owner_id=?", (artifact_id, owner_id)).fetchone()
            else:
                row = conn.execute("SELECT * FROM artifacts WHERE artifact_id=?", (artifact_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        p = self.artifact_dir / d["storage_relpath"]
        if p.exists():
            raw = p.read_bytes()
            d["integrity_ok"] = hashlib.sha256(raw).hexdigest() == d["sha256"]
            if d["media_type"] == "application/json":
                d["content_json"] = json.loads(raw.decode("utf-8"))
            elif d["media_type"].startswith("text/"):
                d["content_text"] = raw.decode("utf-8")
        return d

    # --- Experiments ---
    def save_experiment(
        self,
        *,
        project_id: str,
        owner_id: str,
        workflow_type: str,
        title: str,
        params: dict[str, Any],
        result: dict[str, Any],
        critic: dict[str, Any],
        status: str = "completed",
    ) -> dict[str, Any]:
        eid = f"exp_{uuid4().hex[:10]}"
        ts = _now()
        bundle = json.dumps({"experiment_id": eid, "title": title, "workflow_type": workflow_type, "params": params, "result": result, "critic": critic, "created_at": ts}, sort_keys=True, indent=2).encode("utf-8")
        art = self.save_artifact(project_id, owner_id, f"{eid}_report.json", bundle, "application/json")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO experiments (experiment_id, project_id, owner_id, workflow_type, title, status, params_json, result_json, critic_json, artifact_id, sha256, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (eid, project_id, owner_id, workflow_type, title, status, json.dumps(params), json.dumps(result), json.dumps(critic), art["artifact_id"], art["sha256"], ts),
            )
            conn.execute("UPDATE projects SET updated_at=? WHERE project_id=?", (ts, project_id))
            conn.commit()
        return {"experiment_id": eid, "project_id": project_id, "owner_id": owner_id, "workflow_type": workflow_type, "title": title, "status": status, "params": params, "result": result, "critic": critic, "artifact_id": art["artifact_id"], "sha256": art["sha256"], "created_at": ts}

    def list_experiments(self, project_id: str, owner_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if owner_id is not None:
                rows = conn.execute("SELECT * FROM experiments WHERE project_id=? AND owner_id=? ORDER BY created_at DESC", (project_id, owner_id)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM experiments WHERE project_id=? ORDER BY created_at DESC", (project_id,)).fetchall()
        return [
            {
                "experiment_id": r["experiment_id"],
                "project_id": r["project_id"],
                "workflow_type": r["workflow_type"],
                "title": r["title"],
                "status": r["status"],
                "params": json.loads(r["params_json"]),
                "result": json.loads(r["result_json"]),
                "critic": json.loads(r["critic_json"]),
                "artifact_id": r["artifact_id"],
                "sha256": r["sha256"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def get_experiment(self, experiment_id: str, owner_id: str | None = None) -> dict[str, Any] | None:
        with self._connect() as conn:
            if owner_id is not None:
                r = conn.execute("SELECT * FROM experiments WHERE experiment_id=? AND owner_id=?", (experiment_id, owner_id)).fetchone()
            else:
                r = conn.execute("SELECT * FROM experiments WHERE experiment_id=?", (experiment_id,)).fetchone()
        if not r:
            return None
        return {
            "experiment_id": r["experiment_id"],
            "project_id": r["project_id"],
            "workflow_type": r["workflow_type"],
            "title": r["title"],
            "status": r["status"],
            "params": json.loads(r["params_json"]),
            "result": json.loads(r["result_json"]),
            "critic": json.loads(r["critic_json"]),
            "artifact_id": r["artifact_id"],
            "sha256": r["sha256"],
            "created_at": r["created_at"],
        }
