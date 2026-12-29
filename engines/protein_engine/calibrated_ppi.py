"""Production adapter for calibrated ESM-2 650M PPI inference in Engine 02.

Loads the cached UniProt/ESM-2 650M embedding store (PPI-4 when present) and an optional
InductivePPIHead checkpoint (never fabricating weights or probabilities if missing).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PPI4_EMB = ROOT / "data" / "embeddings" / "esm2_650m_ppi4.npy"
PPI4_IDS = ROOT / "data" / "raw" / "real_world" / "esm2_650m_ppi4_ids.json"
DEFAULT_CKPT = ROOT / "training" / "checkpoints" / "ppi_inductive_head_esm2_650m.pt"


class CalibratedPPIPredictor:
    """Lazy-loading calibrated InductivePPIHead + ESM-2 650M cache lookup."""

    def __init__(
        self,
        *,
        emb_path: Path = PPI4_EMB,
        ids_path: Path = PPI4_IDS,
        checkpoint_path: Path = DEFAULT_CKPT,
    ) -> None:
        self.emb_path = Path(emb_path)
        self.ids_path = Path(ids_path)
        self.checkpoint_path = Path(checkpoint_path)
        self._id_to_idx: dict[str, int] | None = None
        self._embs: np.ndarray | None = None
        self._model: Any = None
        self._temperature: float = 1.0
        self._load_error: str | None = None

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
        if not self.checkpoint_path.exists():
            return False
        try:
            import torch

            from models.protein.ppi_gnn import InductivePPIHead

            sd = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
            state = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
            if isinstance(sd, dict) and "temperature" in sd:
                self._temperature = float(sd["temperature"])
            in_dim = int(sd.get("in_dim", self._embs.shape[1] if self._embs is not None else 1280)) if isinstance(sd, dict) else 1280
            hidden = int(sd.get("hidden_dim", 160)) if isinstance(sd, dict) else 160
            m = InductivePPIHead(in_dim, hidden)
            m.load_state_dict(state, strict=False)
            m.eval()
            self._model = m
            return True
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            return False

    def predict_pair(self, protein_a: str, protein_b: str) -> dict[str, Any]:
        pa, pb = protein_a.strip().upper(), protein_b.strip().upper()
        if not self._ensure_embeddings():
            return {
                "status": "unavailable_missing_embedding_cache",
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
            out["checkpoint_path"] = str(self.checkpoint_path.name)
        return out
