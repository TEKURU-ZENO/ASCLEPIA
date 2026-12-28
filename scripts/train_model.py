"""Blueprint CLI script: train ASCLEPIA task-specific models cleanly."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.schemas.contracts import EngineInput
from engines.multiomics_engine import MultiOmicsEngine
from engines.protein_engine import ProteinIntelligenceEngine
from engines.tissue_engine import SpatialTissueEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ASCLEPIA models.")
    parser.add_argument("--engine", choices=["protein", "multiomics", "tissue"], default="protein")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.engine == "protein":
        out = ProteinIntelligenceEngine().run(EngineInput(task="ppi_train_eval", payload={"epochs": args.epochs}, seed=args.seed))
    elif args.engine == "multiomics":
        out = MultiOmicsEngine().run(EngineInput(task="integrate", payload={"epochs": args.epochs}, seed=args.seed))
    else:
        out = SpatialTissueEngine().run(EngineInput(task="analyze", payload={"epochs": args.epochs}, seed=args.seed))
    print(json.dumps(out.results, indent=2, default=str)[:4000])


if __name__ == "__main__":
    main()
