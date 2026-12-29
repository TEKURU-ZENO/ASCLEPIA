"""Production adapter for calibrated ESM-2 650M PPI inference in Engine 02 (v3.9.0).

Resolves its checkpoint strictly through ``ModelRegistry`` (default:
``ppi_inductive_head_esm2_650m_ppi4``), verifies ``checkpoint_sha256`` at runtime,
loads weights with ``strict=True``, and supports both ``.safetensors`` and ``.pt``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from core.registry.model_registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[2]
PPI4_EMB = ROOT / "data" / "embeddings" / "esm2_650m_ppi4.npy"
PPI4_IDS = ROOT / "data" / "raw" / "real_world" / "esm2_650m_ppi4_ids.json"
DEFAULT_MODEL_ID = "ppi_inductive_head_esm2_650m_ppi4"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class CalibratedPPIPredictor:
    """Registry-backed calibrated InductivePPIHead + ESM-2 650M cache lookup."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        emb_path: Path = PPI4_EMB,
        ids_path: Path = PPI4_IDS,
        registry_path: Path | None = None,
        checkpoint_path: Path | None = None,
        expected_sha256: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.emb_path = Path(emb_path)
        self.ids_path = Path(ids_path)
        self.registry_path = Path(registry_path) if registry_path else (ROOT / "data" / "registry" / "models.json")
        self._explicit_ckpt = Path(checkpoint_path) if checkpoint_path else None
        self._explicit_sha = expected_sha256
        self._resolved_ckpt: Path | None = None
        self._resolved_sha: str | None = None
        self._id_to_idx: dict[str, int] | None = None
        self._embs: np.ndarray | None = None
        self._model: Any = None
        self._temperature: float = 1.0
        self._load_error: str | None = None

    def _resolve_checkpoint(self) -> tuple[Path | None, str | None, float]:
        if self._explicit_ckpt is not None:
            return self._explicit_ckpt, self._explicit_sha, 1.0
        if not self.registry_path.exists():
            return None, None, 1.0
        reg = ModelRegistry(self.registry_path)
        try:
            card = reg.get(self.model_id)
        except Exception:
            return None, None, 1.0
        temp = float(card.extra.get("temperature", 1.0)) if card.extra else 1.0
        if not card.checkpoint_path:
            return None, card.checkpoint_sha256, temp
        return ROOT / card.checkpoint_path, card.checkpoint_sha256, temp

    def _ensure_embeddings(self) -> bool:
        if self._embs is not None and self._id_to_idx is not None:
            return True
        if not self.emb_path.exists() or not self.ids_path.exists():
            self._load_error = "missing_esm2_650m_ppi4_embedding_cache"
            return False
        raw = json.loads(self.ids_path.read_text(encoding="utf-8"))
        ids = raw["protein_ids"] if isinstance(raw, dict) else list(raw)
        self._embs = np.load(self.emb_path, mmap_mode="r")
        self._id_to_idx = {str(pid).upper(): i for i, pid in enumerate(ids)}
        return True

    def _ensure_head(self) -> bool:
        if self._model is not None:
            return True
        ckpt, expected_sha, reg_temp = self._resolve_checkpoint()
        if ckpt is None:
            return False
        # Prefer matching .safetensors sibling when present for safe deserialization
        st_sibling = ckpt.with_suffix(".safetensors")
        load_target = st_sibling if st_sibling.exists() else ckpt
        if not load_target.exists():
            return False

        # Strict SHA-256 verification against registry (never bypass via .safetensors sibling!)
        actual_target_sha = _sha256_file(load_target)
        if expected_sha:
            if load_target == ckpt:
                if actual_target_sha != expected_sha:
                    raise RuntimeError(
                        f"Checkpoint SHA-256 mismatch for '{self.model_id}': "
                        f"expected={expected_sha}, actual={actual_target_sha}"
                    )
            else:
                # Loading .safetensors sibling: verify source .pt AND safetensors sidecar hash chain!
                meta_file = load_target.with_suffix(".meta.json")
                meta_chk = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
                src_pt_sha = meta_chk.get("source_pt_sha256")
                st_sha = meta_chk.get("safetensors_sha256")
                if src_pt_sha != expected_sha or (st_sha and st_sha != actual_target_sha):
                    raise RuntimeError(
                        f"Checkpoint SHA-256 mismatch for '{self.model_id}' (safetensors chain): "
                        f"expected_src={expected_sha}, meta_src={src_pt_sha}"
                    )
        self._resolved_sha = actual_target_sha

        import torch

        from models.protein.ppi_gnn import InductivePPIHead

        if load_target.suffix == ".safetensors":
            from safetensors.torch import load_file

            state = load_file(str(load_target), device="cpu")
            meta_file = load_target.with_suffix(".meta.json")
            meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
            in_dim = int(meta.get("in_dim", self._embs.shape[1] if self._embs is not None else 1280))
            hidden = int(meta.get("hidden_dim", 160))
            self._temperature = float(meta.get("temperature", reg_temp))
        else:
            sd = torch.load(load_target, map_location="cpu", weights_only=True)
            state = sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd
            in_dim = int(sd.get("in_dim", self._embs.shape[1] if self._embs is not None else 1280)) if isinstance(sd, dict) else 1280
            hidden = int(sd.get("hidden_dim", 160)) if isinstance(sd, dict) else 160
            self._temperature = float(sd.get("temperature", reg_temp)) if isinstance(sd, dict) else reg_temp

        model = InductivePPIHead(in_dim, hidden)
        # Strict parameter matching: never silently hide missing or unexpected weights!
        model.load_state_dict(state, strict=True)
        model.eval()
        self._model = model
        self._resolved_ckpt = load_target
        return True

    def predict_pair(self, protein_a: str, protein_b: str, *, assay: str | None = None) -> dict[str, Any]:
        pa, pb = protein_a.strip().upper(), protein_b.strip().upper()
        if not self._ensure_embeddings():
            return {
                "status": "unavailable_missing_embedding_cache",
                "model_id": self.model_id,
                "protein_a": pa,
                "protein_b": pb,
                "cosine_similarity": None,
                "calibrated_probability": None,
                "in_silico_only": True,
                "experimentally_validated": False,
            }
        assert self._embs is not None and self._id_to_idx is not None
        ia, ib = self._id_to_idx.get(pa), self._id_to_idx.get(pb)
        if ia is None or ib is None:
            return {
                "status": "protein_not_in_esm2_650m_cache",
                "model_id": self.model_id,
                "protein_a": pa,
                "protein_b": pb,
                "found_a": ia is not None,
                "found_b": ib is not None,
                "calibrated_probability": None,
                "in_silico_only": True,
                "experimentally_validated": False,
            }
        va = np.asarray(self._embs[ia], dtype=np.float32)
        vb = np.asarray(self._embs[ib], dtype=np.float32)
        cos = float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-8))
        out: dict[str, Any] = {
            "status": "cosine_only_no_checkpoint",
            "model_id": self.model_id,
            "protein_a": pa,
            "protein_b": pb,
            "embedding_model": "facebook/esm2_t33_650M_UR50D",
            "cosine_similarity": round(cos, 5),
            "calibrated_probability": None,
            "temperature": self._temperature,
            "in_silico_only": True,
            "experimentally_validated": False,
        }
        if self._ensure_head() and self._model is not None:
            import torch

            x = torch.tensor(np.vstack([va, vb]), dtype=torch.float32)
            edge = torch.tensor([[0], [1]], dtype=torch.long)
            with torch.no_grad():
                logit = float(self._model(x, edge).item())
            prob = float(1.0 / (1.0 + np.exp(-np.clip(logit / max(self._temperature, 1e-3), -20.0, 20.0))))
            out["status"] = "scored_calibrated_inductive_head"
            out["raw_logit"] = round(logit, 5)
            out["calibrated_probability"] = round(prob, 5)
            out["checkpoint_path"] = self._resolved_ckpt.name if self._resolved_ckpt else None
            out["checkpoint_sha256"] = self._resolved_sha
            out["strict_loaded"] = True
            if assay:
                from engines.protein_engine.assay_aware import AssayAwarePPICalibrator

                cal = getattr(self, "_assay_calibrator", None) or AssayAwarePPICalibrator()
                out["assay_calibration"] = cal.predict_probability(assay, logit)
        return out
