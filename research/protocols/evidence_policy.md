# ASCLEPIA Evidence Policy

- **STRING v12 functional association ≠ direct physical binding**: Every PPI benchmark explicitly records `source_db`, `score_threshold`, `organism`, and `interaction_type="functional_association (STRING combined_score >= 700)"`.
- **ClinVar clinical pathogenicity ≠ biochemical functional impact**: Variant benchmarks declare target scope explicitly.
- **Historical/superseded results** are preserved with `status="superseded_historical"` — never silently overwritten or adjusted post-hoc.
- **Every published metric** must reference the exact dataset SHA-256, split definition hash, model checkpoint hash, and Git commit SHA.
