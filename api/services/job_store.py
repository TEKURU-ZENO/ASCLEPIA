"""Phase 11: SQLite-persisted durable job store replacing volatile in-memory job tracking."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class SQLiteJobStore:
    """Thread-safe lightweight SQLite job metadata store surviving API restarts."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    submitted_at TEXT NOT NULL,
                    finished_at TEXT,
                    result_json TEXT,
                    error TEXT
                )
                """
            )

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=10.0)

    def upsert(self, job: dict[str, Any]) -> None:
        with self._conn() as con:
            con.execute(
                """
                INSERT INTO jobs (job_id, kind, status, submitted_at, finished_at, result_json, error)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    status=excluded.status,
                    finished_at=excluded.finished_at,
                    result_json=excluded.result_json,
                    error=excluded.error
                """,
                (
                    job["job_id"],
                    job["kind"],
                    job["status"],
                    job["submitted_at"],
                    job.get("finished_at"),
                    json.dumps(job["result"], default=str) if job.get("result") is not None else None,
                    job.get("error"),
                ),
            )

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._conn() as con:
            row = con.execute(
                "SELECT job_id, kind, status, submitted_at, finished_at, result_json, error FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "job_id": row[0],
            "kind": row[1],
            "status": row[2],
            "submitted_at": row[3],
            "finished_at": row[4],
            "result": json.loads(row[5]) if row[5] is not None else None,
            "error": row[6],
        }

    def list_recent(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT job_id, kind, status, submitted_at, finished_at, error FROM jobs ORDER BY submitted_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {"job_id": r[0], "kind": r[1], "status": r[2], "submitted_at": r[3], "finished_at": r[4], "error": r[5]}
            for r in rows
        ]

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if not job or job["status"] in {"completed", "failed", "cancelled", "interrupted"}:
            return False
        job["status"] = "cancelled"
        job["finished_at"] = datetime.now(timezone.utc).isoformat()
        self.upsert(job)
        return True

    def recover_orphaned_jobs(self) -> int:
        """Mark jobs left in queued/running across a server restart as interrupted."""
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as con:
            cur = con.execute(
                "UPDATE jobs SET status='interrupted', finished_at=?, error='Server restarted before completion' "
                "WHERE status IN ('queued', 'running')",
                (now,),
            )
            return int(cur.rowcount or 0)
