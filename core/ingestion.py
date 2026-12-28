"""Core data ingestion helper for Phase 0 smoke checks and dataset registration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.config.loader import AsclepiaConfig
from core.registry.dataset_registry import DatasetMetadata, DatasetRegistry


def ingest_json_dataset(
    source_path: str | Path,
    *,
    dataset_id: str,
    name: str,
    version: str,
    source: str,
    license_name: str,
    scale: str,
    registry: DatasetRegistry,
    description: str = "",
    is_synthetic_or_fixture: bool = False,
) -> tuple[DatasetMetadata, Any]:
    """Validate, load, and register a JSON biological dataset."""
    src = Path(source_path)
    data = json.loads(src.read_text(encoding="utf-8"))
    n_samples = len(data) if isinstance(data, (list, dict)) else None
    meta = DatasetMetadata(
        dataset_id=dataset_id,
        name=name,
        version=version,
        source=source,
        license=license_name,
        scale=scale,
        format="json",
        description=description,
        path=str(src),
        n_samples=n_samples,
        is_synthetic_or_fixture=is_synthetic_or_fixture,
    )
    registered = registry.register(meta)
    return registered, data


def run_sample_ingestion(config: AsclepiaConfig) -> dict[str, Any]:
    """Run a deterministic Phase 0 sample ingestion check."""
    sample_dir = config.resolve_path(config.paths.external_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_file = sample_dir / "sample_metadata.json"
    if not sample_file.exists():
        sample_file.write_text(
            json.dumps(
                [
                    {"gene": "TP53", "uniprot": "P04637", "pathway": "p53 signaling"},
                    {"gene": "KRAS", "uniprot": "P01116", "pathway": "MAPK/RAS signaling"},
                ],
                indent=2,
            ),
            encoding="utf-8",
        )
    registry = DatasetRegistry(config.resolve_path(config.paths.registry_dir) / "datasets.json")
    meta, payload = ingest_json_dataset(
        sample_file,
        dataset_id="asclepia_sample_genes_v0.1",
        name="ASCLEPIA Minimal Sample Gene Fixture",
        version="0.1.0",
        source="internal_curated_fixture",
        license_name="Apache-2.0",
        scale="genome",
        registry=registry,
        description="Minimal two-gene fixture for Phase 0 ingestion verification.",
        is_synthetic_or_fixture=True,
    )
    return {"dataset": meta.model_dump(), "records": len(payload)}
