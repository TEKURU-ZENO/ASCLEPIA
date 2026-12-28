"""Runtime scientific evidence & data-classification enforcement policies (P2/P9)."""

from __future__ import annotations

from core.schemas.contracts import EvidenceLevel, EvidenceRecord


def classify_dataset_flags(*, is_synthetic: bool, is_fixture: bool) -> str:
    if is_synthetic:
        return "synthetic"
    if is_fixture:
        return "fixture"
    return "real_public"


def enforce_non_promotion(
    records: list[EvidenceRecord],
    *,
    uses_synthetic: bool,
    uses_fixture: bool,
) -> list[EvidenceRecord]:
    """Never allow synthetic or fixture runs to be promoted as experimental evidence."""
    if not (uses_synthetic or uses_fixture):
        return records
    out: list[EvidenceRecord] = []
    for r in records:
        if r.evidence_level in {EvidenceLevel.EXPERIMENTAL, EvidenceLevel.DATABASE_CURATED}:
            downgraded = EvidenceLevel.HYPOTHESIS if uses_synthetic else EvidenceLevel.MODEL_PREDICTION
            out.append(
                r.model_copy(
                    update={
                        "evidence_level": downgraded,
                        "metadata": {
                            **r.metadata,
                            "downgraded_from": r.evidence_level.value,
                            "downgrade_reason": "synthetic_or_fixture_input_cannot_promote_to_experimental",
                        },
                    }
                )
            )
        else:
            out.append(r)
    return out
