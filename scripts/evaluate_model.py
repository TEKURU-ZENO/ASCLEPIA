"""Blueprint CLI script: evaluate models and run full benchmark suite."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.benchmarks.run_all_benchmarks import run_all

if __name__ == "__main__":
    run_all()
