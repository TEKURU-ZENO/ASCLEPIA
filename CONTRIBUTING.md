# Contributing to ASCLEPIA

Thank you for contributing to ASCLEPIA!

## Principles
1. **Scientific honesty first**: Never claim experimental validation for *in silico* predictions. Explicitly represent missing evidence and unsupported cross-scale transitions.
2. **Prevent data leakage**: Use entity-aware, patient-aware, or sequence-similarity-aware train/val/test splits for biological tasks.
3. **Deterministic engine APIs**: Engines must run reproducibly without an LLM. Agent orchestration sits strictly above deterministic engine contracts.
4. **No large artifacts in Git**: Store datasets, embeddings, and model checkpoints externally and register metadata in `data/registry/`.
5. **Test every module**: Every engine requires unit tests, integration tests, and scientific validation tests.

## Development Workflow
```bash
pytest
```
Please include tests, type annotations, and documentation updates with every pull request.
