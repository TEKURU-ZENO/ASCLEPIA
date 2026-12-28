"""Dataset metadata registry ensuring source, license, version, and checksum tracking."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from core.exceptions.errors import RegistryError
from core.provenance.tracker import file_checksum


class DatasetMetadata(BaseModel):
    dataset_id: str
    name: str
    version: str
    source: str
    license: str
    scale: str
    format: str
    description: str = ""
    path: str | None = None
    source_uri: str | None = None
    source_version: str | None = None
    retrieved_at: str | None = None
    checksum_sha256: str | None = None
    processed_sha256: str | None = None
    n_samples: int | None = None
    n_nodes: int | None = None
    n_edges: int | None = None
    organism: str | None = None
    assembly: str | None = None
    preprocessing_version: str = "1.0.0"
    is_synthetic: bool = False
    is_fixture: bool = False
    is_synthetic_or_fixture: bool = False
    registered_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tags: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


class DatasetRegistry:
    """JSON-backed registry of biological datasets with checksum verification."""

    def __init__(self, registry_path: str | Path = "data/registry/datasets.json") -> None:
        self.registry_path = Path(registry_path)
        self._datasets: dict[str, DatasetMetadata] = {}
        if self.registry_path.exists():
            self._load()

    def _load(self) -> None:
        raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
        for key, item in raw.items():
            self._datasets[key] = DatasetMetadata.model_validate(item)

    def _save(self) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: v.model_dump() for k, v in sorted(self._datasets.items())}
        self.registry_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def register(self, metadata: DatasetMetadata, *, overwrite: bool = True) -> DatasetMetadata:
        if metadata.dataset_id in self._datasets and not overwrite:
            raise RegistryError(f"Dataset already registered: {metadata.dataset_id}")
        if metadata.path and Path(metadata.path).exists() and not metadata.checksum_sha256:
            metadata = metadata.model_copy(update={"checksum_sha256": file_checksum(metadata.path)})
        self._datasets[metadata.dataset_id] = metadata
        self._save()
        return metadata

    def get(self, dataset_id: str) -> DatasetMetadata:
        if dataset_id not in self._datasets:
            raise RegistryError(f"Dataset not found: {dataset_id}")
        return self._datasets[dataset_id]

    def list(self, *, scale: str | None = None) -> list[DatasetMetadata]:
        items = list(self._datasets.values())
        if scale:
            items = [d for d in items if d.scale == scale]
        return items

    def verify_checksum(self, dataset_id: str) -> bool:
        meta = self.get(dataset_id)
        if not meta.path or not meta.checksum_sha256:
            return False
        p = Path(meta.path)
        if not p.exists():
            return False
        return file_checksum(p) == meta.checksum_sha256
