"""Export local PyTorch checkpoints to safe ``.safetensors`` + ``.meta.json`` sidecars."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "training" / "checkpoints"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export_one(pt_path: Path) -> bool:
    import torch
    from safetensors.torch import save_file

    if not pt_path.exists():
        print(f"[SKIP] Missing: {pt_path.name}")
        return False
    sd = torch.load(pt_path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        tensors = {k: v.contiguous() for k, v in sd["state_dict"].items()}
        meta = {k: v for k, v in sd.items() if k != "state_dict"}
    elif isinstance(sd, dict) and "lora_state_dict" in sd:
        tensors = {f"lora::{k}": v.contiguous() for k, v in sd["lora_state_dict"].items()}
        for k, v in sd.get("head_state_dict", {}).items():
            tensors[f"head::{k}"] = v.contiguous()
        meta = {"config": sd.get("config", {})}
    else:
        tensors = {k: v.contiguous() for k, v in sd.items()}
        meta = {}

    st_path = pt_path.with_suffix(".safetensors")
    save_file(tensors, str(st_path))
    meta["source_pt"] = pt_path.name
    meta["source_pt_sha256"] = _sha256(pt_path)
    meta["safetensors_sha256"] = _sha256(st_path)
    meta["n_tensors"] = len(tensors)
    meta_path = st_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[OK] {st_path.name} ({st_path.stat().st_size / 1e6:.2f} MB, {len(tensors)} tensors, sha={meta['safetensors_sha256'][:12]})")
    return True


def main() -> int:
    targets = [
        CKPT_DIR / "ppi_inductive_head_esm2_650m_ppi4.pt",
        CKPT_DIR / "esm2_650m_lora_ppi_v38.pt",
    ]
    n = sum(export_one(t) for t in targets)
    print(f"Exported {n}/{len(targets)} checkpoints to safetensors.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
