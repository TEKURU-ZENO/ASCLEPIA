"""v4.5.0: Hybrid Compute Scheduler (local_cpu / local_gpu / optional cloud_gpu routing)."""

from __future__ import annotations

import os
import platform
from typing import Any


def detect_compute_capabilities() -> dict[str, Any]:
    """Detect real local CPU & GPU resources without failing when CUDA/torch is absent."""
    caps: dict[str, Any] = {
        "platform": platform.platform(),
        "cpu_count": os.cpu_count() or 1,
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": 0.0,
        "cloud_gpu_configured": bool(os.getenv("ASCLEPIA_CLOUD_GPU_URL", "").strip()),
    }
    try:
        import torch

        if torch.cuda.is_available():
            caps["cuda_available"] = True
            caps["gpu_name"] = torch.cuda.get_device_name(0)
            caps["gpu_vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
    except Exception:
        pass
    return caps


def route_task(task_kind: str, *, required_vram_gb: float = 0.0) -> dict[str, Any]:
    """Select execution backend based on hardware availability, task VRAM, and cloud config."""
    caps = detect_compute_capabilities()
    if required_vram_gb <= 0.0:
        backend = "local_cpu"
        reason = "Lightweight CPU/LP/ODE/API task."
    elif caps["cuda_available"] and caps["gpu_vram_gb"] >= required_vram_gb:
        backend = "local_gpu"
        reason = f"Local GPU ({caps['gpu_name']}, {caps['gpu_vram_gb']} GB) satisfies {required_vram_gb} GB requirement."
    elif caps["cloud_gpu_configured"]:
        backend = "cloud_gpu"
        reason = f"Local VRAM ({caps['gpu_vram_gb']} GB) below {required_vram_gb} GB; routing to configured cloud worker."
    else:
        backend = "local_cpu"
        reason = f"Requested {required_vram_gb} GB VRAM unavailable locally and no cloud GPU configured; falling back to local_cpu."
    return {"task_kind": task_kind, "selected_backend": backend, "required_vram_gb": required_vram_gb, "reason": reason, "capabilities": caps}
