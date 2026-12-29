"""Singleton service container wiring all ASCLEPIA engines, KG, registries, cache, and agents."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from agents import AsclepiaOrchestrator
from core.config.loader import AsclepiaConfig, load_config
from core.interfaces import EngineRegistry
from core.monitoring.tracker import ExperimentTracker
from core.registry.dataset_registry import DatasetRegistry
from core.registry.model_registry import ModelRegistry
from engines.cellular_engine import CellularSimulationEngine
from engines.design_engine import BiologicalDesignEngine
from engines.genome_engine import GenomeEvolutionEngine
from engines.integration_engine import IntegrationEngine
from engines.multiomics_engine import MultiOmicsEngine
from engines.protein_engine import ProteinIntelligenceEngine
from engines.tissue_engine import SpatialTissueEngine
from api.services.job_store import SQLiteJobStore
from core.memory.hypothesis_store import SQLiteHypothesisStore
from knowledge_graph import build_reference_knowledge_graph
from knowledge_graph.builders import build_multi_assay_kg_v2

ROOT = Path(__file__).resolve().parents[2]


class AsclepiaService:
    """Central backend service supporting deterministic caching and async job execution."""

    def __init__(self, config: AsclepiaConfig | None = None) -> None:
        self.config = config or load_config("configs/default.yaml", base_dir=ROOT)
        self.kg_mode = os.getenv("ASCLEPIA_KG_MODE", "reference").lower()
        self.kg = build_multi_assay_kg_v2(use_snapshot=True) if self.kg_mode == "full" else build_reference_knowledge_graph()
        self.genome_engine = GenomeEvolutionEngine(self.config.get_engine_config("genome"))
        self.protein_engine = ProteinIntelligenceEngine(self.config.get_engine_config("protein"))
        self.cellular_engine = CellularSimulationEngine(self.config.get_engine_config("cellular"))
        self.multiomics_engine = MultiOmicsEngine(self.config.get_engine_config("multiomics"))
        self.tissue_engine = SpatialTissueEngine(self.config.get_engine_config("tissue"))
        self.design_engine = BiologicalDesignEngine(self.config.get_engine_config("design"))
        self.integration_engine = IntegrationEngine(
            self.config.get_engine_config("integration"),
            kg=self.kg,
            genome_engine=self.genome_engine,
            protein_engine=self.protein_engine,
            cellular_engine=self.cellular_engine,
            multiomics_engine=self.multiomics_engine,
            tissue_engine=self.tissue_engine,
        )
        self.registry = EngineRegistry()
        for eng in (
            self.genome_engine,
            self.protein_engine,
            self.cellular_engine,
            self.multiomics_engine,
            self.tissue_engine,
            self.design_engine,
            self.integration_engine,
        ):
            self.registry.register(eng)

        self.orchestrator = AsclepiaOrchestrator()
        self.dataset_registry = DatasetRegistry(self.config.resolve_path(self.config.paths.registry_dir) / "datasets.json")
        self.model_registry = ModelRegistry(self.config.resolve_path(self.config.paths.registry_dir) / "models.json")
        self.tracker = ExperimentTracker(self.config.resolve_path(self.config.paths.experiments_dir))
        self._cache: dict[str, dict[str, Any]] = {}
        self.job_store = SQLiteJobStore(self.config.resolve_path(self.config.paths.experiments_dir) / "jobs.sqlite")
        self.job_store.recover_orphaned_jobs()
        self.hypothesis_store = SQLiteHypothesisStore(self.config.resolve_path(self.config.paths.experiments_dir) / "hypotheses.sqlite")
        self._jobs: dict[str, dict[str, Any]] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._job_callables: dict[str, tuple[str, Any, tuple, dict]] = {}
        self._executor = ThreadPoolExecutor(max_workers=2)

    def cache_key(self, namespace: str, payload: dict[str, Any]) -> str:
        raw = json.dumps({"ns": namespace, "payload": payload}, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:20]

    def get_cached(self, key: str) -> dict[str, Any] | None:
        return self._cache.get(key)

    def set_cached(self, key: str, value: dict[str, Any]) -> None:
        if len(self._cache) > 128:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = value

    def submit_job(self, kind: str, fn, *args, **kwargs) -> dict[str, Any]:
        job_id = uuid4().hex[:12]
        job_record = {
            "job_id": job_id,
            "kind": kind,
            "status": "queued",
            "submitted_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None,
            "result": None,
            "error": None,
        }
        cancel_ev = threading.Event()
        self._cancel_events[job_id] = cancel_ev
        self._job_callables[job_id] = (kind, fn, args, kwargs)
        self._jobs[job_id] = job_record
        self.job_store.upsert(job_record)

        def _runner() -> None:
            if cancel_ev.is_set() or (self.job_store.get(job_id) or {}).get("status") == "cancelled":
                return
            self._jobs[job_id]["status"] = "running"
            self.job_store.upsert(self._jobs[job_id])
            try:
                res = fn(*args, **kwargs)
                if cancel_ev.is_set() or (self.job_store.get(job_id) or {}).get("status") == "cancelled":
                    return
                self._jobs[job_id]["result"] = res
                self._jobs[job_id]["status"] = "completed"
            except Exception as exc:
                if cancel_ev.is_set():
                    return
                self._jobs[job_id]["error"] = str(exc)
                self._jobs[job_id]["status"] = "failed"
            finally:
                if not cancel_ev.is_set() and (self.job_store.get(job_id) or {}).get("status") != "cancelled":
                    self._jobs[job_id]["finished_at"] = datetime.now(timezone.utc).isoformat()
                    self.job_store.upsert(self._jobs[job_id])

        self._executor.submit(_runner)
        return self._jobs[job_id]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        return self._jobs.get(job_id) or self.job_store.get(job_id)

    def cancel_job(self, job_id: str) -> bool:
        ev = self._cancel_events.get(job_id)
        if ev is not None:
            ev.set()
        ok = self.job_store.cancel(job_id)
        if ok and job_id in self._jobs:
            self._jobs[job_id]["status"] = "cancelled"
            self._jobs[job_id]["finished_at"] = datetime.now(timezone.utc).isoformat()
        return ok

    def retry_job(self, job_id: str) -> dict[str, Any] | None:
        meta = self._job_callables.get(job_id)
        if meta is None:
            return None
        kind, fn, args, kwargs = meta
        return self.submit_job(kind, fn, *args, **kwargs)


_service_instance: AsclepiaService | None = None


def get_service() -> AsclepiaService:
    global _service_instance
    if _service_instance is None:
        _service_instance = AsclepiaService()
    return _service_instance
