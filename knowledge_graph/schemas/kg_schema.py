"""Typed entity and relationship schema for the ASCLEPIA Biological Knowledge Graph."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class EntityType(str, Enum):
    GENE = "Gene"
    TRANSCRIPT = "Transcript"
    VARIANT = "Variant"
    PROTEIN = "Protein"
    PATHWAY = "Pathway"
    REACTION = "Reaction"
    METABOLITE = "Metabolite"
    CELL_TYPE = "CellType"
    TISSUE = "Tissue"
    DISEASE = "Disease"
    DRUG = "Drug"


class RelationType(str, Enum):
    TRANSCRIBED_TO = "TRANSCRIBED_TO"
    ENCODES = "ENCODES"
    AFFECTS_TRANSCRIPT = "AFFECTS_TRANSCRIPT"
    MAPS_TO_PROTEIN = "MAPS_TO_PROTEIN"
    INTERACTS_WITH = "INTERACTS_WITH"
    PARTICIPATES_IN = "PARTICIPATES_IN"
    CATALYZES = "CATALYZES"
    PRODUCES = "PRODUCES"
    CONSUMES = "CONSUMES"
    EXPRESSED_IN = "EXPRESSED_IN"
    BELONGS_TO = "BELONGS_TO"
    ASSOCIATED_WITH = "ASSOCIATED_WITH"
    TARGETS = "TARGETS"


class KGNode(BaseModel):
    node_id: str
    entity_type: EntityType
    name: str
    properties: dict[str, Any] = Field(default_factory=dict)


class KGEdge(BaseModel):
    source_id: str
    target_id: str
    relation: RelationType
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    source: str = "curated_reference"
    properties: dict[str, Any] = Field(default_factory=dict)
