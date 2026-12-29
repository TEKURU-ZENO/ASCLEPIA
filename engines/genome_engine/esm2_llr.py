"""Residue-specific ESM-2 masked-marginal LLR scorer for Engine 01 (cache-first, zero fabrication).

Computes ``LLR = log P(alt | masked context) - log P(wt | masked context)`` in a local
context window centered on the exact mutated amino acid position.
Uses ``local_files_only=True`` by default so offline runs never hit the network.
"""

from __future__ import annotations

from typing import Any

import numpy as np

DEFAULT_MODEL_ID = "facebook/esm2_t33_650M_UR50D"


class ESM2MissenseLLRScorer:
    """Lazy-loading residue-specific ESM-2 masked-marginal scorer."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        local_files_only: bool = True,
        window_size: int = 251,
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.local_files_only = local_files_only
        self.window_size = max(31, int(window_size))
        self.device = device
        self._tok: Any = None
        self._mlm: Any = None
        self._device_obj: Any = None
        self._load_error: str | None = None

    def _ensure_loaded(self) -> bool:
        if self._mlm is not None:
            return True
        if self._load_error is not None:
            return False
        try:
            import torch
            from transformers import AutoModelForMaskedLM, AutoTokenizer

            dev = torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
            dtype = torch.float16 if dev.type == "cuda" else torch.float32
            self._tok = AutoTokenizer.from_pretrained(self.model_id, local_files_only=self.local_files_only)
            self._mlm = AutoModelForMaskedLM.from_pretrained(
                self.model_id,
                local_files_only=self.local_files_only,
                dtype=dtype,
            ).to(dev).eval()
            self._device_obj = dev
            return True
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            return False

    def score_one(self, wt_seq: str, pos_1idx: int, alt_aa: str) -> dict[str, Any]:
        """Score a single missense substitution against its exact WT protein sequence."""
        seq = wt_seq.strip().upper()
        alt = alt_aa.strip().upper()
        pos0 = int(pos_1idx) - 1
        if pos0 < 0 or pos0 >= len(seq):
            raise ValueError(f"Position {pos_1idx} out of bounds for sequence length {len(seq)}")
        wt = seq[pos0]
        if wt == alt:
            return {
                "status": "synonymous_zero_llr",
                "wt_aa": wt,
                "alt_aa": alt,
                "position": int(pos_1idx),
                "llr": 0.0,
                "model_id": self.model_id,
                "window_size": self.window_size,
                "in_silico_only": True,
                "experimentally_validated": False,
            }
        if not self._ensure_loaded():
            return {
                "status": "unavailable_requires_cached_esm2_weights",
                "error": self._load_error,
                "wt_aa": wt,
                "alt_aa": alt,
                "position": int(pos_1idx),
                "llr": None,
                "model_id": self.model_id,
                "in_silico_only": True,
                "experimentally_validated": False,
            }

        import torch

        half = self.window_size // 2
        s = max(0, pos0 - half)
        e = min(len(seq), pos0 + half + 1)
        win = seq[s:e]
        tok_pos = (pos0 - s) + 1  # +1 for BOS token
        enc = self._tok(win, return_tensors="pt", add_special_tokens=True).to(self._device_obj)
        enc["input_ids"][0, tok_pos] = self._tok.mask_token_id
        with torch.no_grad():
            logits = self._mlm(**enc).logits[0, tok_pos].float()
            lp = torch.log_softmax(logits, dim=-1)
        vocab = self._tok.get_vocab()
        wt_id = vocab.get(wt, 0)
        alt_id = vocab.get(alt, 0)
        llr = float(lp[alt_id].item() - lp[wt_id].item())
        return {
            "status": "scored_masked_marginal_llr",
            "wt_aa": wt,
            "alt_aa": alt,
            "position": int(pos_1idx),
            "llr": round(llr, 5),
            "risk_score_sigmoid_neg_llr": round(float(1.0 / (1.0 + np.exp(np.clip(llr, -15.0, 15.0)))), 5),
            "model_id": self.model_id,
            "window_size": self.window_size,
            "context_range_1idx": [s + 1, e],
            "in_silico_only": True,
            "experimentally_validated": False,
        }

    def release(self) -> None:
        if self._mlm is not None:
            del self._mlm
            self._mlm = None
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
