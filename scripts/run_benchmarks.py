"""Phase 1: Unified single CLI benchmark runner across all 7 ASCLEPIA engines & agents.

Usage:
  python scripts/run_benchmarks.py --engine list
  python scripts/run_benchmarks.py --engine genome
  python scripts/run_benchmarks.py --engine agents
  python scripts/run_benchmarks.py --engine all
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RUNNERS: dict[str, str] = {
    "protein": "scripts/run_phase2_protein_baselines.py",
    "genome": "scripts/run_phase3_genome_complete.py",
    "cellular_multiomics_spatial_integration": "scripts/run_phases_4_to_9.py",
    "agents": "scripts/run_phase10_agent_eval.py",
    "deep_v36": "scripts/run_v36_deep_science.py",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="ASCLEPIA Unified Benchmark Runner")
    parser.add_argument("--engine", default="list", choices=["list", "all", *RUNNERS.keys()])
    args = parser.parse_args()

    if args.engine == "list":
        print("Available unified benchmark suites:")
        for k, v in RUNNERS.items():
            print(f"  --engine {k:40s} -> {v}")
        return

    targets = list(RUNNERS.items()) if args.engine == "all" else [(args.engine, RUNNERS[args.engine])]
    for name, rel in targets:
        print(f"\n>>> Running [{name}] ({rel})...", flush=True)
        rc = subprocess.call([sys.executable, "-u", str(ROOT / rel)], cwd=ROOT)
        if rc != 0:
            raise SystemExit(f"Benchmark [{name}] failed with exit code {rc}")
    print("\n[OK] All requested benchmark suites completed cleanly.")


if __name__ == "__main__":
    main()
