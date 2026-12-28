"""DNA sequence tokenization, k-mer/biophysical embeddings, and foundation model adapter."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from engines.genome_engine.variants import validate_dna


def kmer_tokenize(seq: str, k: int = 4) -> list[str]:
    clean = validate_dna(seq)
    if len(clean) < k:
        return [clean]
    return [clean[i : i + k] for i in range(len(clean) - k + 1)]


class DNASequenceEncoder:
    """Offline-ready DNA embedding extractor with optional DNABERT-2/NT adapter."""

    def __init__(
        self,
        *,
        kmer_size: int = 4,
        embedding_dim: int = 64,
        huggingface_id: str = "zhihan1996/DNABERT-2-117M",
        use_pretrained_if_cached: bool = False,
    ) -> None:
        self.kmer_size = kmer_size
        self.embedding_dim = embedding_dim
        self.huggingface_id = huggingface_id
        self.use_pretrained_if_cached = use_pretrained_if_cached
        self._hf_model = None
        self._hf_tokenizer = None
        self.active_model_id = f"asclepia_dna_kmer{kmer_size}_d{embedding_dim}"
        if use_pretrained_if_cached:
            self._try_load_hf()

    def _try_load_hf(self) -> None:
        try:
            import os
            from transformers import AutoModel, AutoTokenizer

            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            self._hf_tokenizer = AutoTokenizer.from_pretrained(self.huggingface_id, local_files_only=True)
            self._hf_model = AutoModel.from_pretrained(self.huggingface_id, local_files_only=True)
            self._hf_model.eval()
            self.active_model_id = self.huggingface_id
        except Exception:
            self._hf_model = None
            self._hf_tokenizer = None

    def embed_one(self, seq: str) -> np.ndarray:
        clean = validate_dna(seq)
        if self._hf_model is not None and self._hf_tokenizer is not None:
            import torch

            with torch.no_grad():
                toks = self._hf_tokenizer(clean, return_tensors="pt", truncation=True, max_length=512)
                out = self._hf_model(**toks).last_hidden_state.squeeze(0)
                vec = out.mean(dim=0).cpu().numpy().astype(np.float32)
                return vec / (np.linalg.norm(vec) + 1e-8)

        # Deterministic hashed k-mer bag-of-words + nucleotide/CpG biophysical features
        vec = np.zeros(self.embedding_dim, dtype=np.float32)
        kmers = kmer_tokenize(clean, self.kmer_size)
        for km in kmers:
            h = int(hashlib.blake2b(km.encode("ascii"), digest_size=4).hexdigest(), 16)
            idx = h % max(self.embedding_dim - 8, 1)
            sign = 1.0 if (h & 1) == 0 else -1.0
            vec[idx] += sign

        if len(kmers) > 0:
            vec[: self.embedding_dim - 8] /= float(np.sqrt(len(kmers)))

        n = len(clean)
        gc = (clean.count("G") + clean.count("C")) / n
        cpg = clean.count("CG") / max(n - 1, 1)
        at_skew = (clean.count("A") - clean.count("T")) / max(clean.count("A") + clean.count("T"), 1)
        gc_skew = (clean.count("G") - clean.count("C")) / max(clean.count("G") + clean.count("C"), 1)
        tail = np.array(
            [
                clean.count("A") / n,
                clean.count("C") / n,
                clean.count("G") / n,
                clean.count("T") / n,
                gc,
                cpg,
                at_skew,
                gc_skew,
            ],
            dtype=np.float32,
        )
        vec[-8:] = tail
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-8 else vec

    def metadata(self) -> dict[str, Any]:
        return {
            "active_model_id": self.active_model_id,
            "kmer_size": self.kmer_size,
            "embedding_dim": self.embedding_dim,
            "pretrained_loaded": self._hf_model is not None,
        }
