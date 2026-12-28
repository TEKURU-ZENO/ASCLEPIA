"""CLI entrypoint to execute ASCLEPIA sample pipelines."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config.loader import load_config
from core.ingestion import run_sample_ingestion
from core.logging.logger import get_logger

logger = get_logger("asclepia.cli")


def main() -> None:
    cfg = load_config("configs/default.yaml", base_dir=ROOT)
    logger.info("Loaded %s v%s (seed=%d)", cfg.project.name, cfg.project.version, cfg.project.seed)
    result = run_sample_ingestion(cfg)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
