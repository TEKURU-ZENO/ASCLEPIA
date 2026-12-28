"""Common abstract interface and registry for all ASCLEPIA biological engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from core.exceptions.errors import EngineNotFoundError
from core.provenance.tracker import stable_hash
from core.schemas.contracts import (
    BiologicalScale,
    EngineInput,
    EngineOutput,
    ProvenanceRecord,
)


class BaseBiologicalEngine(ABC):
    """Contract implemented by all seven ASCLEPIA biological engines."""

    name: str
    version: str = "0.1.0"
    scale: BiologicalScale
    supported_tasks: tuple[str, ...] = ()

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config: dict[str, Any] = dict(config or {})

    @abstractmethod
    def run(self, request: EngineInput) -> EngineOutput:
        """Execute a deterministic biological analysis or simulation task."""

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "scale": self.scale.value,
            "supported_tasks": list(self.supported_tasks),
        }

    def make_provenance(
        self,
        request: EngineInput,
        *,
        model_id: str | None = None,
        dataset_ids: list[str] | None = None,
        parent_run_ids: list[str] | None = None,
        parameters: dict[str, Any] | None = None,
    ) -> ProvenanceRecord:
        return ProvenanceRecord(
            run_id=request.run_id,
            step_name=f"{self.name}.{request.task}",
            engine_name=self.name,
            engine_version=self.version,
            model_id=model_id,
            dataset_ids=list(dataset_ids or []),
            seed=request.seed,
            config_hash=stable_hash(self.config),
            input_checksum=stable_hash(request.payload),
            parent_run_ids=list(parent_run_ids or []),
            parameters=dict(parameters or {}),
        )


class EngineRegistry:
    """Thread-safe lookup registry mapping engine names to live instances."""

    def __init__(self) -> None:
        self._engines: dict[str, BaseBiologicalEngine] = {}

    def register(self, engine: BaseBiologicalEngine) -> None:
        self._engines[engine.name] = engine

    def get(self, name: str) -> BaseBiologicalEngine:
        if name not in self._engines:
            raise EngineNotFoundError(
                f"Engine '{name}' is not registered. Available: {sorted(self._engines)}"
            )
        return self._engines[name]

    def list(self) -> list[dict[str, Any]]:
        return [e.describe() for e in self._engines.values()]

    def names(self) -> list[str]:
        return sorted(self._engines.keys())
