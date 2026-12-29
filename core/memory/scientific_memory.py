"""v4.3.0: Multi-layer Scientific Memory (episodic, semantic claims & contradiction detection)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ScientificMemory:
    """Stores episodic experiment outcomes, semantic entity-claim links & flags contradictions."""

    def __init__(self, db_path: str | Path = "experiments/scientific_memory.sqlite") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memory_claims (
                    claim_id TEXT PRIMARY KEY,
                    memory_type TEXT NOT NULL,
                    entity TEXT NOT NULL,
                    polarity TEXT NOT NULL,
                    statement TEXT NOT NULL,
                    provenance_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.commit()

    def record(
        self,
        *,
        claim_id: str,
        entity: str,
        statement: str,
        memory_type: str = "semantic",
        polarity: str = "positive",
        provenance: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ts = datetime.now(timezone.utc).isoformat()
        prov = provenance or {}
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO memory_claims (claim_id, memory_type, entity, polarity, statement, provenance_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (claim_id, memory_type, entity.upper(), polarity.lower(), statement, json.dumps(prov), ts),
            )
            conn.commit()
        return {"claim_id": claim_id, "entity": entity.upper(), "memory_type": memory_type, "polarity": polarity.lower(), "statement": statement, "created_at": ts}

    def detect_contradictions(self, entity: str | None = None) -> list[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            if entity:
                rows = conn.execute("SELECT claim_id, entity, polarity, statement FROM memory_claims WHERE entity=?", (entity.upper(),)).fetchall()
            else:
                rows = conn.execute("SELECT claim_id, entity, polarity, statement FROM memory_claims").fetchall()
        by_ent: dict[str, list[dict[str, str]]] = {}
        for cid, ent, pol, stmt in rows:
            by_ent.setdefault(ent, []).append({"claim_id": cid, "polarity": pol, "statement": stmt})
        out = []
        for ent, items in by_ent.items():
            pols = {x["polarity"] for x in items}
            if "positive" in pols and "negative" in pols:
                out.append({"entity": ent, "n_claims": len(items), "claims": items})
        return out

    def summary(self) -> dict[str, Any]:
        with sqlite3.connect(self.db_path) as conn:
            total = conn.execute("SELECT COUNT(*) FROM memory_claims").fetchone()[0]
            by_type = dict(conn.execute("SELECT memory_type, COUNT(*) FROM memory_claims GROUP BY memory_type").fetchall())
        conflicts = self.detect_contradictions()
        return {"total_claims": int(total), "by_type": by_type, "n_contradictions": len(conflicts), "contradictions": conflicts[:10]}
