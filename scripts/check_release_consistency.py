"""Release-integrity consistency audit across README, manuscript, model registry, and manifests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    errors: list[str] = []
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    ms = (ROOT / "research" / "publications" / "manuscript_draft.md").read_text(encoding="utf-8")
    models = json.loads((ROOT / "data" / "registry" / "models.json").read_text(encoding="utf-8"))
    ledger_lines = [
        json.loads(ln)
        for ln in (ROOT / "research" / "results" / "benchmark_ledger.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    # 1. Manuscript header must NOT carry stale pre-v3.8 version tag when v3.8+ manifests exist
    first_lines = "\n".join(ms.splitlines()[:10])
    if (ROOT / "research" / "results" / "manifests" / "v38_production_closure_suite.json").exists():
        if "v3.7.0-validated" in first_lines and "v3.8" not in first_lines and "v3.9" not in first_lines and "v4.0" not in first_lines:
            errors.append("Manuscript header is stale (still references v3.7.0-validated instead of latest manifest).")

    # 2. Check README and manuscript agree on safety flags
    for name, txt in (("README.md", readme), ("manuscript_draft.md", ms)):
        if "in_silico_only" not in txt or "experimentally_validated=False" not in txt:
            errors.append(f"{name} missing explicit in_silico_only / experimentally_validated=False safety declaration.")

    # 3. Every ledger artifact must exist on disk
    for entry in ledger_lines:
        art = entry.get("artifact")
        if art and not (ROOT / art).exists():
            errors.append(f"Ledger entry '{entry.get('benchmark_id')}' points to missing artifact: {art}")

    # 4. Every current_verified model referencing a checkpoint_path must declare checkpoint_sha256
    for mid, card in models.items():
        if card.get("status") == "current_verified" and card.get("checkpoint_path"):
            if not card.get("checkpoint_sha256"):
                errors.append(f"current_verified model '{mid}' has checkpoint_path without checkpoint_sha256.")

    # 5. CalibratedPPIPredictor default model_id must exist in models.json
    ppi_default = "ppi_inductive_head_esm2_650m_ppi4"
    if ppi_default not in models:
        errors.append(f"Default CalibratedPPIPredictor model '{ppi_default}' missing from models.json.")

    if errors:
        for e in errors:
            print(f"[FAIL] {e}")
        return 1
    print(f"[OK] Release consistency verified across README, manuscript, {len(models)} model cards, and {len(ledger_lines)} ledger entries.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
