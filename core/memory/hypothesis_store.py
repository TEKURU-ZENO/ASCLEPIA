"""Persistent SQLite Hypothesis & Experiment Memory for ASCLEPIA v4.1.0."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class SQLiteHypothesisStore:
    """Tracks proposed, supported_in_silico, insufficient_evidence, and rejected hypotheses."""

    def __init__(self, db_path: str | Path = "experiments/hypotheses.sqlite") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS hypotheses (
                    hypothesis_id TEXT PRIMARY KEY,
                    statement TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save(self, record: dict[str, Any]) -> dict[str, Any]:
        hid = str(record["hypothesis_id"])
        stmt = str(record["statement"])
        status = str(record.get("status", "proposed"))
        ts = datetime.now(timezone.utc).isoformat()
        payload = {**record, "hypothesis_id": hid, "statement": stmt, "status": status, "updated_at": ts}
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO hypotheses (hypothesis_id, statement, status, payload_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(hypothesis_id) DO UPDATE SET
                    statement=excluded.statement,
                    status=excluded.status,
                    payload_json=excluded.payload_json,
                    updated_at=excluded.updated_at
                """,
                (hid, stmt, status, json.dumps(payload), ts),
            )
            conn.commit()
        return payload

    def get(self, hypothesis_id: str) -> dict[str, Any] | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT payload_json FROM hypotheses WHERE hypothesis_id=?", (hypothesis_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def list_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute("SELECT payload_json FROM hypotheses ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
        return [json.loads(r[0]) for r in rows]
