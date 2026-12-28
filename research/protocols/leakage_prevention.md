# ASCLEPIA Leakage Prevention Policy

- **Adversarial tests** live in `tests/leakage/` and run with every `pytest` execution.
- **Negative-population matching**: Negatives must match the endpoint-membership rule of positives so classifiers cannot exploit population identity instead of biological interaction evidence.
- **Degree matching**: Match negative pairs on **training-graph degree bins only** — never inspect test-graph degrees.
- **Data classification**: `is_synthetic` and `is_fixture` are distinct explicit flags in `DatasetMetadata`. Synthetic or fixture data must never be silently promoted to experimental evidence.
- **No silent entity substitution**: Unrecognized gene or drug identifiers must return `INSUFFICIENT_EVIDENCE` / `UNSUPPORTED`, never substitute defaults such as `KRAS` or `trametinib`.
