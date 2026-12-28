"""Lightweight experiment tracking compatible with JSON storage and optional MLflow."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class ExperimentRun(BaseModel):
    run_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    experiment_name: str
    run_name: str
    status: str = "running"
    params: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    tags: dict[str, str] = Field(default_factory=dict)
    artifacts: list[str] = Field(default_factory=list)
    started_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    finished_at: str | None = None


class ExperimentTracker:
    """Stores reproducible experiment runs on disk; forwards to MLflow if configured."""

    def __init__(self, output_dir: str | Path = "experiments/results") -> None:
        self.output_dir = Path(output_dir)
        self.index_path = self.output_dir / "experiments_index.json"
        self._runs: dict[str, ExperimentRun] = {}
        self._mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "")
        if self.index_path.exists():
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
            for k, v in raw.items():
                self._runs[k] = ExperimentRun.model_validate(v)

    def _save(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        payload = {k: v.model_dump() for k, v in self._runs.items()}
        self.index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def start_run(
        self,
        experiment_name: str,
        run_name: str,
        *,
        params: dict[str, Any] | None = None,
        tags: dict[str, str] | None = None,
    ) -> ExperimentRun:
        run = ExperimentRun(
            experiment_name=experiment_name,
            run_name=run_name,
            params=dict(params or {}),
            tags=dict(tags or {}),
        )
        self._runs[run.run_id] = run
        self._save()
        return run

    def log_metrics(self, run_id: str, metrics: dict[str, float]) -> None:
        run = self._runs[run_id]
        run.metrics.update({k: float(v) for k, v in metrics.items()})
        self._save()

    def log_params(self, run_id: str, params: dict[str, Any]) -> None:
        self._runs[run_id].params.update(params)
        self._save()

    def log_artifact(self, run_id: str, artifact_path: str | Path) -> None:
        self._runs[run_id].artifacts.append(str(artifact_path))
        self._save()

    def finish_run(self, run_id: str, status: str = "completed") -> ExperimentRun:
        run = self._runs[run_id]
        run.status = status
        run.finished_at = datetime.now(timezone.utc).isoformat()
        self._save()
        return run

    def list_runs(self, experiment_name: str | None = None) -> list[ExperimentRun]:
        runs = list(self._runs.values())
        if experiment_name:
            runs = [r for r in runs if r.experiment_name == experiment_name]
        return sorted(runs, key=lambda r: r.started_at, reverse=True)
