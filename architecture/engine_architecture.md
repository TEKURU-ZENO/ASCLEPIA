# ASCLEPIA Engine Architecture

Every engine inherits from `core.interfaces.BaseBiologicalEngine` and communicates exclusively through typed Pydantic v2 contracts (`EngineInput`, `EngineOutput`, `EvidenceRecord`, `UncertaintyEstimate`, `ProvenanceRecord`).

## Contract Invariants
- `in_silico_only`: Always `True` for computational outputs until externally verified.
- `experimentally_validated`: Always `False` unless backed by verified experimental assay metadata.
- `provenance`: Captures engine version, seed, config hash, input checksum, dataset IDs, model ID, and parent run IDs.
- **No silent hallucination**: Missing biological mappings emit `ScaleTransition(status=TransitionStatus.INSUFFICIENT_EVIDENCE)` rather than inventing downstream effects.
