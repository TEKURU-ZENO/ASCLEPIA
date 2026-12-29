"""Phase 1: One-command public-clone dataset setup & SHA-256 verifier.

Usage:
  python scripts/setup_data.py --verify     # Verify existing local datasets against datasets.json
  python scripts/setup_data.py --list       # List required vs optional datasets & download URLs
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REG_PATH = ROOT / "data" / "registry" / "datasets.json"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="ASCLEPIA dataset setup & checksum verifier")
    parser.add_argument("--verify", action="store_true", help="Verify local files against SHA-256 registry")
    parser.add_argument("--list", action="store_true", help="List all registered datasets and availability")
    args = parser.parse_args()

    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    if args.list or not args.verify:
        for did, meta in sorted(reg.items()):
            rp = meta.get("path") or ""
            ok = "PRESENT" if (rp and (ROOT / rp).exists()) else "MISSING"
            cls = "SYNTH" if meta.get("is_synthetic") else ("FIXTURE" if meta.get("is_fixture") else "REAL")
            print(f"[{ok:7s}] [{cls:7s}] {did:38s} -> {rp} ({meta.get('source', '')})")
        print(f"\nTotal registered datasets: {len(reg)}")
        print("Re-acquisition scripts: scripts/download_wave2_datasets.py, scripts/fetch_v31_external.py, notebooks/asclepia_colab_t4_ppi4.ipynb")
        return

    ok_c, miss_c, bad_c = 0, 0, 0
    for did, meta in sorted(reg.items()):
        rp = meta.get("path") or ""
        fp = ROOT / rp
        if not rp or not fp.exists():
            miss_c += 1
            print(f"[MISSING] {did}: {rp}")
            continue
        actual = sha256_file(fp)
        expected = meta.get("checksum_sha256")
        if expected and actual != expected:
            bad_c += 1
            print(f"[MISMATCH] {did}: expected={expected[:12]} actual={actual[:12]}")
        else:
            ok_c += 1
    print(f"\nVerify summary: ok={ok_c}, missing={miss_c}, mismatches={bad_c}")
    if bad_c > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
