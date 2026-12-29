"""Environment, hardware, package, and local dataset availability checker (Phase 1)."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = (
    "numpy", "scipy", "scikit-learn", "pandas", "pydantic", "pyyaml",
    "biopython", "networkx", "torch", "torch_geometric", "transformers",
    "fastapi", "httpx", "pytest", "langgraph",
)


def main() -> None:
    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            versions[pkg] = "not_installed"
    cuda_info = {"available": False}
    try:
        import torch
        cuda_info = {
            "available": bool(torch.cuda.is_available()),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0.0,
        }
    except Exception:
        pass
    reg = json.loads((ROOT / "data" / "registry" / "datasets.json").read_text(encoding="utf-8"))
    present = sum(1 for m in reg.values() if m.get("path") and (ROOT / m["path"]).exists())
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cuda": cuda_info,
        "packages": versions,
        "registry_datasets_total": len(reg),
        "registry_datasets_present_local": present,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
