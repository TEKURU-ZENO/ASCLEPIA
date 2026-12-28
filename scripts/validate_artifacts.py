"""Release-time artifact & registry integrity validator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    errors: list[str] = []
    reg_path = ROOT / "data" / "registry" / "datasets.json"
    data = json.loads(reg_path.read_text(encoding="utf-8"))
    for did, meta in data.items():
        p = meta.get("path") or ""
        if ":\\" in p or p.startswith("/Users/") or p.startswith("/home/"):
            errors.append(f"Non-portable path in dataset '{did}': {p}")
        if "is_synthetic" not in meta or "is_fixture" not in meta:
            errors.append(f"Missing explicit is_synthetic/is_fixture flags in '{did}'")
        if not meta.get("checksum_sha256"):
            errors.append(f"Missing checksum_sha256 in '{did}'")

    ledger = ROOT / "research" / "results" / "benchmark_ledger.jsonl"
    if not ledger.exists():
        errors.append("Missing research/results/benchmark_ledger.jsonl")
    else:
        for i, line in enumerate(ledger.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            for req in ("benchmark_id", "status", "git_commit", "dataset_sha256"):
                if req not in obj:
                    errors.append(f"Ledger line {i} missing required field '{req}'")

    if errors:
        for e in errors:
            print(f"[FAIL] {e}")
        return 1
    print(f"[OK] Validated {len(data)} portable dataset entries and benchmark ledger.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
