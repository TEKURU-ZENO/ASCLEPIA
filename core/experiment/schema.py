"""Phase 1: Canonical experiment, split, model, and provenance schemas."""

from __future__ import annotations

import hashlib
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


def sha256_file(path: str | Path) -> str | None:
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def capture_git_provenance(
    repo_root: str | Path,
    *,
    script_path: str | Path | None = None,
    require_clean: bool = False,
) -> dict[str, Any]:
    root = Path(repo_root)
    commit = "unknown"
    is_dirty = None
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip()
        is_dirty = bool(status)
    except Exception:
        pass
    if require_clean and is_dirty:
        raise RuntimeError(
            f"Release-grade benchmark requires a clean working tree (git_dirty=False), "
            f"but repo at {commit[:7]} has uncommitted changes."
        )
    lock_p = root / "requirements.lock"
    return {
        "git_commit": commit,
        "git_dirty": is_dirty,
        "run_grade": "release_clean" if is_dirty is False else "draft_dirty",
        "script_path": str(Path(script_path).resolve().relative_to(root.resolve())).replace("\\", "/")
        if script_path and Path(script_path).exists()
        else (str(script_path) if script_path else None),
        "script_sha256": sha256_file(script_path) if script_path else None,
        "requirements_lock_sha256": sha256_file(lock_p),
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }


class SplitManifest(BaseModel):
    strategy: str
    seeds: list[int] = Field(default_factory=list)
    test_fraction: float = Field(default=0.2, ge=0.0, le=1.0)
    negative_sampling: str | None = None
    n_train: int = 0
    n_test: int = 0
    n_clusters: int | None = None
    leakage_checks_passed: bool = True


class ModelArtifactManifest(BaseModel):
    model_id: str
    version: str
    engine: str
    architecture: str
    base_model_id: str | None = None
    checkpoint_path_rel: str | None = None
    checkpoint_sha256: str | None = None
    training_dataset_ids: list[str] = Field(default_factory=list)
    status: str = "current_verified"
    in_silico_only: bool = True
    experimentally_validated: bool = False


class ExperimentManifest(BaseModel):
    experiment_id: str
    engine: str
    task: str
    dataset_ids: list[str] = Field(default_factory=list)
    dataset_sha256: dict[str, str] = Field(default_factory=dict)
    split: SplitManifest
    models: list[ModelArtifactManifest] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    in_silico_only: bool = True
    experimentally_validated: bool = False
