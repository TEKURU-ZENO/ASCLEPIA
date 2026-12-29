"""Model card and versioned model registry."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from core.exceptions.errors import RegistryError


class ModelCard(BaseModel):
    model_id: str
    name: str
    version: str
    engine: str
    category: str  # foundation_adapter | task_specific | simulator | integration | generative
    architecture: str
    training_dataset_ids: list[str] = Field(default_factory=list)
    split_strategy: str = "unspecified"
    metrics: dict[str, float] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    intended_use: str = ""
    license: str = "Apache-2.0"
    checkpoint_path: str | None = None
    checkpoint_sha256: str | None = None
    base_model_id: str | None = None
    status: str = "current_verified"
    registered_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    extra: dict[str, Any] = Field(default_factory=dict)


class ModelRegistry:
    """JSON-backed registry of model cards and evaluation metrics."""

    def __init__(self, registry_path: str | Path = "data/registry/models.json") -> None:
        self.registry_path = Path(registry_path)
        self._models: dict[str, ModelCard] = {}
        if self.registry_path.exists():
            self._load()

    def _load(self) -> None:
        raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
        for key, item in raw.items():
            self._models[key] = ModelCard.model_validate(item)

    def _save(self) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: v.model_dump() for k, v in sorted(self._models.items())}
        self.registry_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def register(self, card: ModelCard, *, overwrite: bool = True) -> ModelCard:
        if card.model_id in self._models and not overwrite:
            raise RegistryError(f"Model already registered: {card.model_id}")
        self._models[card.model_id] = card
        self._save()
        return card

    def get(self, model_id: str) -> ModelCard:
        if model_id not in self._models:
            raise RegistryError(f"Model not found: {model_id}")
        return self._models[model_id]

    def list(self, *, engine: str | None = None) -> list[ModelCard]:
        items = list(self._models.values())
        if engine:
            items = [m for m in items if m.engine == engine]
        return items
