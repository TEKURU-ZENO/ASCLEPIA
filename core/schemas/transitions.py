"""Formal Biological Transition Framework contracts for ASCLEPIA v3.10.0+.

Enforces the non-negotiable scientific rule:
``INSUFFICIENT_EVIDENCE``, ``UNAVAILABLE``, and ``REJECTED`` transitions MUST NOT
emit a numerical biological prediction (``numeric_effect`` must be ``None``).
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class TransitionContractStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    SUPPORTED_WITH_ASSUMPTIONS = "SUPPORTED_WITH_ASSUMPTIONS"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    UNAVAILABLE = "UNAVAILABLE"
    REJECTED = "REJECTED"


class CausalEvidenceTier(str, Enum):
    CORRELATION = "correlation"
    PREDICTIVE_ASSOCIATION = "predictive_association"
    MECHANISTIC_SIMULATION = "mechanistic_simulation"
    PERTURBATION_SUPPORTED_CAUSAL = "perturbation_supported_causal"
    EXPERIMENTALLY_VALIDATED_CAUSAL = "experimentally_validated_causal"


_NON_NUMERIC_STATUSES = {
    TransitionContractStatus.INSUFFICIENT_EVIDENCE,
    TransitionContractStatus.UNAVAILABLE,
    TransitionContractStatus.REJECTED,
}


class BiologicalTransition(BaseModel):
    """Typed, testable cross-scale biological mapping with explicit refusal semantics."""

    transition_id: str
    from_scale: str
    to_scale: str
    input_entity: str
    output_entity: str | None = None
    status: TransitionContractStatus
    causal_tier: CausalEvidenceTier
    model_or_source: str
    numeric_effect: float | None = None
    uncertainty_std: float | None = None
    assumptions: list[str] = Field(default_factory=list)
    failure_reason: str | None = None
    evidence_summary: str = ""
    details: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _enforce_no_fabricated_numbers(self) -> "BiologicalTransition":
        if self.status in _NON_NUMERIC_STATUSES and self.numeric_effect is not None:
            raise ValueError(
                f"Transition '{self.transition_id}' has status={self.status.value} and MUST NOT "
                f"carry a numeric_effect (got {self.numeric_effect})."
            )
        return self


class CrossScaleDAGReport(BaseModel):
    """Structured multi-scale transition chain with explicit stopping point."""

    workflow_id: str
    query_entity: str
    transitions: list[BiologicalTransition]
    stopped_at_transition: str | None = None
    supported_hop_count: int = 0
    propagated_uncertainty: dict[str, Any] | None = None
    in_silico_only: bool = True
    experimentally_validated: bool = False
    clinical_use_permitted: bool = False
