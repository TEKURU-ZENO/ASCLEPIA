"""Blueprint CLI script: run cross-scale ASCLEPIA simulations from the command line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipelines import run_drug_response_pipeline, run_mutation_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an ASCLEPIA cross-scale simulation.")
    parser.add_argument("--mode", choices=["mutation", "drug"], default="mutation")
    parser.add_argument("--gene", default="KRAS")
    parser.add_argument("--drug", default="trametinib")
    parser.add_argument("--include-tissue", action="store_true")
    parser.add_argument("--include-multiomics", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "drug":
        out = run_drug_response_pipeline(args.drug, seed=args.seed)
    else:
        out = run_mutation_pipeline(
            args.gene,
            include_tissue=args.include_tissue,
            include_multiomics=args.include_multiomics,
            seed=args.seed,
        )
    print(json.dumps(out.model_dump(), indent=2))


if __name__ == "__main__":
    main()
