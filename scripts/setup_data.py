"""Phase 0 (v3.7): Strict public-clone dataset setup & SHA-256 verifier.

By default, ``--verify`` exits with code 1 on ANY missing required dataset OR checksum mismatch.
Pass ``--allow-missing`` only for partial development environments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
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
    parser = argparse.ArgumentParser(description="ASCLEPIA dataset setup & strict checksum verifier")
    parser.add_argument("--verify", action="store_true", help="Fail on missing required datasets or SHA-256 mismatches")
    parser.add_argument("--allow-missing", action="store_true", help="Do not fail on missing files (check mismatches only)")
    parser.add_argument("--fetch-public", action="store_true", help="Run public dataset acquisition scripts")
    parser.add_argument("--build-kg-snapshot", action="store_true", help="Build safe JSONL.gz KG v2.1 snapshot in data/cache/")
    parser.add_argument("--readiness-report", type=str, default="", help="Write machine-readable required/optional/external readiness JSON")
    parser.add_argument("--list", action="store_true", help="List all registered datasets and availability")
    args = parser.parse_args()

    if args.readiness_report:
        reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
        entries = {}
        counts = {"required": {"present": 0, "missing": 0}, "optional": {"present": 0, "missing": 0}, "external": {"present": 0, "missing": 0}}
        for did, meta in sorted(reg.items()):
            rp = meta.get("path") or ""
            present = bool(rp and (ROOT / rp).exists())
            tier = "required" if (meta.get("is_fixture") or "ppi" in did or "clinvar" in did) else ("external" if "bioplex" in did or "huri" in did else "optional")
            counts[tier]["present" if present else "missing"] += 1
            entries[did] = {"tier": tier, "present": present, "path": rp, "checksum_sha256": meta.get("checksum_sha256"), "is_synthetic": meta.get("is_synthetic")}
        out_rp = Path(args.readiness_report)
        out_rp.parent.mkdir(parents=True, exist_ok=True)
        out_rp.write_text(json.dumps({"counts": counts, "datasets": entries}, indent=2), encoding="utf-8")
        print(f"[OK] Wrote readiness report to {out_rp}: {counts}")
        if not args.verify and not args.fetch_public and not args.list and not args.build_kg_snapshot:
            return

    if args.build_kg_snapshot:
        sys.path.insert(0, str(ROOT))
        from knowledge_graph.builders import build_multi_assay_kg_v2, save_kg_snapshot

        kg = build_multi_assay_kg_v2(use_snapshot=False)
        out_p = save_kg_snapshot(kg)
        s = kg.summary()
        print(f"[OK] Saved KG v2.1 snapshot: {out_p} ({out_p.stat().st_size / 1e6:.2f} MB, {s['n_nodes']} nodes, {s['n_edges']} edges)")
        if not args.verify and not args.fetch_public and not args.list:
            return

    if args.fetch_public:
        for script in ("scripts/download_wave2_datasets.py", "scripts/fetch_v31_external.py"):
            sp = ROOT / script
            if sp.exists():
                print(f">>> Running {script}...", flush=True)
                rc = subprocess.call([sys.executable, "-u", str(sp)], cwd=ROOT)
                if rc != 0:
                    raise SystemExit(f"Fetch script failed: {script} (exit {rc})")

    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    if args.list or (not args.verify and not args.fetch_public):
        for did, meta in sorted(reg.items()):
            rp = meta.get("path") or ""
            ok = "PRESENT" if (rp and (ROOT / rp).exists()) else "MISSING"
            cls = "SYNTH" if meta.get("is_synthetic") else ("FIXTURE" if meta.get("is_fixture") else "REAL")
            print(f"[{ok:7s}] [{cls:7s}] {did:38s} -> {rp} ({meta.get('source', '')})")
        print(f"\nTotal registered datasets: {len(reg)}")
        print("Re-acquisition: python scripts/setup_data.py --fetch-public")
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
    if bad_c > 0 or (miss_c > 0 and not args.allow_missing):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
