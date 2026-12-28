"""Typed Pydantic v2 contracts shared across all ASCLEPIA engines, pipelines, and agents."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class BiologicalScale(str, Enum):
    GENOME = "genome"
    PROTEOME = "proteome"
    CELL = "cell"
    MULTIOMICS = "multiomics"
    TISSUE = "tissue"
    DESIGN = "design"
    ORGANISM = "organism"
    SYSTEM = "system"


class EvidenceLevel(str, Enum):
    EXPERIMENTAL = "experimental"
    DATABASE_CURATED = "database_curated"
    PHYSICS_SIMULATION = "physics_simulation"
    MODEL_PREDICTION = "model_prediction"
    HYPOTHESIS = "hypothesis"
    INSUFFICIENT = "insufficient"


class TransitionStatus(str, Enum):
    SUPPORTED = "supported"
    PARTIAL = "partial"
    UNSUPPORTED = "unsupported"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class UncertaintyEstimate(BaseModel):
    mean: float | None = None
    std: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    method: str = "heuristic"
    notes: str = ""


class EvidenceRecord(BaseModel):
    evidence_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    source: str
    evidence_level: EvidenceLevel
    description: str
    score: float | None = None
    reference: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProvenanceRecord(BaseModel):
    run_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    step_name: str
    engine_name: str
    engine_version: str
    model_id: str | None = None
    dataset_ids: list[str] = Field(default_factory=list)
    seed: int = 42
    config_hash: str = ""
    input_checksum: str = ""
    parent_run_ids: list[str] = Field(default_factory=list)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    parameters: dict[str, Any] = Field(default_factory=dict)


class ScaleTransition(BaseModel):
    source_scale: BiologicalScale
    target_scale: BiologicalScale
    status: TransitionStatus
    mapping_method: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""
    evidence: list[EvidenceRecord] = Field(default_factory=list)


class GenomicVariant(BaseModel):
    chrom: str
    pos: int = Field(ge=1)
    ref: str = Field(min_length=1)
    alt: str = Field(min_length=1)
    gene: str | None = None
    transcript_id: str | None = None
    build: str = "GRCh38"
    variant_id: str | None = None

    @property
    def canonical_id(self) -> str:
        if self.variant_id:
            return self.variant_id
        c = self.chrom if self.chrom.startswith("chr") else f"chr{self.chrom}"
        return f"{c}:{self.pos}:{self.ref.upper()}>{self.alt.upper()}"


class ProteinRecord(BaseModel):
    protein_id: str
    gene_symbol: str | None = None
    sequence: str = Field(min_length=1)
    organism: str = "Homo sapiens"
    source: str = "reference"
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExecutionStatus(str, Enum):
    SUCCESS = "SUCCESS"
    PARTIAL = "PARTIAL"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    UNSUPPORTED = "UNSUPPORTED"
    FAILED = "FAILED"


class EngineInput(BaseModel):
    task: str
    payload: dict[str, Any] = Field(default_factory=dict)
    run_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    request_id: str | None = None
    dataset_refs: list[str] = Field(default_factory=list)
    model_refs: list[str] = Field(default_factory=list)
    configuration: dict[str, Any] = Field(default_factory=dict)
    seed: int = 42
    metadata: dict[str, Any] = Field(default_factory=dict)


class EngineOutput(BaseModel):
    engine_name: str
    engine_version: str
    scale: BiologicalScale
    task: str
    status: str = "ok"
    execution_status: ExecutionStatus = ExecutionStatus.SUCCESS
    results: dict[str, Any] = Field(default_factory=dict)
    uncertainty: UncertaintyEstimate | None = None
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    provenance: ProvenanceRecord
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    is_synthetic: bool = False
    is_fixture: bool = False
    in_silico_only: bool = True
    experimentally_validated: bool = False
