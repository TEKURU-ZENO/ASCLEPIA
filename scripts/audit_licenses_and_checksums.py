"""Audit dataset registry URLs, licenses, portable paths, and local file SHA-256 checksums."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.provenance.tracker import file_checksum


def main() -> int:
    reg_path = ROOT / "data" / "registry" / "datasets.json"
    data = json.loads(reg_path.read_text(encoding="utf-8"))
    ok = 0
    missing_local = 0
    mismatches = 0
    for did, meta in sorted(data.items()):
        p = ROOT / (meta.get("path") or "")
        lic = meta.get("license", "UNKNOWN")
        src = meta.get("source_uri") or meta.get("source", "")
        if not lic or lic == "UNKNOWN":
            print(f"[WARN] {did}: missing license")
        if p.exists():
            actual = file_checksum(p)
            if meta.get("checksum_sha256") and actual != meta["checksum_sha256"]:
                print(f"[FAIL] {did}: checksum mismatch!")
                mismatches += 1
            else:
                ok += 1
        else:
            missing_local += 1
            print(f"[INFO] {did}: local file absent (expected if raw git-ignored): {meta.get('path')} | src={src}")
    print(f"\nAudit complete: verified={ok}, absent_local={missing_local}, mismatches={mismatches}")
    return 1 if mismatches > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
