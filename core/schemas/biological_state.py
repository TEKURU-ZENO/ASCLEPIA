"""v4.4.0: Unified Cross-Scale BiologicalEntity & BiologicalState schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class BiologicalEntity(BaseModel):
    entity_id: str
    entity_type: str  # gene | variant | transcript | protein | pathway | cell | tissue | organ
    scale: str  # genome | proteome | cellular | tissue | organism
    organism: str = "Homo sapiens"
    context: str | None = None
    reference_id: str | None = None


class BiologicalState(BaseModel):
    state_id: str
    entity: BiologicalEntity
    measurements: dict[str, Any] = Field(default_factory=dict)
    predictions: dict[str, Any] = Field(default_factory=dict)
    conditions: dict[str, Any] = Field(default_factory=dict)
    timepoint: str | None = None
    uncertainty: dict[str, Any] | None = None
    provenance_id: str | None = None
    in_silico_only: bool = True
    experimentally_validated: bool = False
