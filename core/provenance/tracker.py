"""Deterministic hashing and provenance DAG tracking."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from core.schemas.contracts import ProvenanceRecord


def stable_hash(obj: Any) -> str:
    """Compute a deterministic SHA-256 short digest for any JSON-serializable object."""
    serialized = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()[:16]


def file_checksum(path: str | Path) -> str:
    """Compute SHA-256 checksum of a file on disk."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class ProvenanceTracker:
    """Records a directed acyclic graph of execution steps for full reproducibility."""

    def __init__(self, persist_path: str | Path | None = None) -> None:
        self._records: list[ProvenanceRecord] = []
        self._by_id: dict[str, ProvenanceRecord] = {}
        self.persist_path = Path(persist_path) if persist_path else None

    def record(
        self,
        *,
        step_name: str,
        engine_name: str,
        engine_version: str,
        model_id: str | None = None,
        dataset_ids: list[str] | None = None,
        seed: int = 42,
        config: dict[str, Any] | None = None,
        input_data: Any = None,
        parent_run_ids: list[str] | None = None,
        parameters: dict[str, Any] | None = None,
        run_id: str | None = None,
    ) -> ProvenanceRecord:
        kwargs: dict[str, Any] = {
            "step_name": step_name,
            "engine_name": engine_name,
            "engine_version": engine_version,
            "model_id": model_id,
            "dataset_ids": list(dataset_ids or []),
            "seed": seed,
            "config_hash": stable_hash(config or {}),
            "input_checksum": stable_hash(input_data) if input_data is not None else "",
            "parent_run_ids": list(parent_run_ids or []),
            "parameters": dict(parameters or {}),
        }
        if run_id:
            kwargs["run_id"] = run_id
        rec = ProvenanceRecord(**kwargs)
        self._records.append(rec)
        self._by_id[rec.run_id] = rec
        if self.persist_path:
            self.save(self.persist_path)
        return rec

    @property
    def records(self) -> list[ProvenanceRecord]:
        return list(self._records)

    def get(self, run_id: str) -> ProvenanceRecord | None:
        return self._by_id.get(run_id)

    def lineage(self, run_id: str) -> list[ProvenanceRecord]:
        """Return ancestor records in topological order leading up to run_id."""
        visited: set[str] = set()
        ordered: list[ProvenanceRecord] = []

        def dfs(rid: str) -> None:
            if rid in visited or rid not in self._by_id:
                return
            visited.add(rid)
            rec = self._by_id[rid]
            for parent in rec.parent_run_ids:
                dfs(parent)
            ordered.append(rec)

        dfs(run_id)
        return ordered

    def to_dict(self) -> dict[str, Any]:
        return {"records": [r.model_dump() for r in self._records]}

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p
