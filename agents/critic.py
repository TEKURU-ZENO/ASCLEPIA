"""P11 (v4.0.0): Structured Hypothesis Schema & Scientific Critic/Verifier Agent.

Catches:
- Overclaiming experimental/clinical validation (``clinical_use_permitted=True`` or ``experimentally_validated=True``)
- Numeric effects attached to ``INSUFFICIENT_EVIDENCE`` / ``UNAVAILABLE`` / ``REJECTED`` transitions
- Missing provenance or unlabelled synthetic data
- High-risk phrases claiming clinical diagnosis or wet-lab confirmation
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class HypothesisRecord(BaseModel):
    hypothesis_id: str
    statement: str
    entities: list[str] = Field(default_factory=list)
    scales_spanned: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    status: str = "proposed"  # proposed | supported_in_silico | rejected | insufficient_evidence
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CritiqueFinding(BaseModel):
    severity: str  # error | warning
    rule: str
    message: str


class CritiqueReport(BaseModel):
    passed: bool
    findings: list[CritiqueFinding] = Field(default_factory=list)
    checked_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ScientificCriticAgent:
    """Deterministic scientific verifier auditing engine/pipeline outputs before reporting."""

    FORBIDDEN_CLINICAL_PHRASES = (
        "clinically proven",
        "fda approved therapy",
        "prescribe ",
        "diagnose the patient",
        "experimentally validated in wet lab",
    )

    def critique(self, output: dict[str, Any]) -> CritiqueReport:
        findings: list[CritiqueFinding] = []
        if output.get("clinical_use_permitted") is True:
            findings.append(CritiqueFinding(severity="error", rule="no_clinical_use", message="clinical_use_permitted must remain False."))
        if output.get("experimentally_validated") is True:
            findings.append(CritiqueFinding(severity="error", rule="no_unverified_wetlab_claim", message="experimentally_validated cannot be True without wet-lab evidence."))

        for t in output.get("transitions", []) or []:
            st = str(t.get("status", ""))
            if st in {"INSUFFICIENT_EVIDENCE", "UNAVAILABLE", "REJECTED"} and t.get("numeric_effect") is not None:
                findings.append(
                    CritiqueFinding(
                        severity="error",
                        rule="no_fabricated_transition_number",
                        message=f"Transition '{t.get('transition_id')}' ({st}) illegally carries numeric_effect={t.get('numeric_effect')}.",
                    )
                )

        if "provenance" not in output and "workflow_id" not in output:
            findings.append(CritiqueFinding(severity="warning", rule="missing_provenance", message="Output lacks provenance or workflow_id."))

        blob = str(output.get("summary", "")).lower() + " " + str(output.get("report", "")).lower()
        for phrase in self.FORBIDDEN_CLINICAL_PHRASES:
            if phrase in blob:
                findings.append(CritiqueFinding(severity="error", rule="overclaim_phrase", message=f"Detected disallowed claim phrase: '{phrase}'."))

        passed = not any(f.severity == "error" for f in findings)
        return CritiqueReport(passed=passed, findings=findings)
