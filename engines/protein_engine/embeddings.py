"""Protein embedding extraction with disk caching and optional ESM-2 adapter."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import numpy as np

from engines.protein_engine.sequences import AA_CHARGE_PH74, KD_HYDROPATHY

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {aa: i for i, aa in enumerate(AA_ORDER)}
AA_POLAR = set("DEHKNQRSTY")
AA_ALIPHATIC = set("AVIL")
AA_AROMATIC = set("FWY")
AA_TINY = set("AGST")
AA_SMALL = set("ACDGNPSTV")


class ProteinEmbeddingExtractor:
    """Produces fixed-dimension protein embeddings with SHA-256 disk caching.

    Uses a deterministic biophysical + positional + dipeptide spectral representation
    by default so all workflows run reproducibly offline. Can optionally load a
    locally cached HuggingFace ESM-2 model when ``use_pretrained_if_cached=True``.
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        *,
        provider: str = "local_biophysical_spectral",
        huggingface_id: str = "facebook/esm2_t6_8M_UR50D",
        use_pretrained_if_cached: bool = False,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.embedding_dim = embedding_dim
        self.provider = provider
        self.huggingface_id = huggingface_id
        self.use_pretrained_if_cached = use_pretrained_if_cached
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._hf_model = None
        self._hf_tokenizer = None
        self.active_model_id = f"asclepia_biophysical_spectral_d{embedding_dim}"
        # Deterministic orthogonal projection matrix for dipeptide frequencies (400 -> dim)
        rng = np.random.default_rng(2026)
        self._proj = rng.normal(0.0, 1.0 / np.sqrt(400.0), size=(400, embedding_dim)).astype(np.float32)

        if self.use_pretrained_if_cached:
            self._try_load_esm2()

    def _try_load_esm2(self) -> None:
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

    def _cache_path(self, sequence: str) -> Path | None:
        if not self.cache_dir:
            return None
        key = hashlib.sha256(f"{self.active_model_id}:{sequence}".encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{key}.npy"

    def _biophysical_embed(self, sequence: str) -> np.ndarray:
        seq = sequence.upper()
        n = max(len(seq), 1)
        # 20 AA composition
        aa_comp = np.zeros(20, dtype=np.float32)
        hydro = np.zeros(n, dtype=np.float32)
        charge = np.zeros(n, dtype=np.float32)
        dipep = np.zeros(400, dtype=np.float32)
        for i, ch in enumerate(seq):
            if ch in AA_IDX:
                aa_comp[AA_IDX[ch]] += 1.0
            hydro[i] = KD_HYDROPATHY.get(ch, 0.0) / 4.5
            charge[i] = AA_CHARGE_PH74.get(ch, 0.0)
            if i + 1 < n and ch in AA_IDX and seq[i + 1] in AA_IDX:
                dipep[AA_IDX[ch] * 20 + AA_IDX[seq[i + 1]]] += 1.0
        aa_comp /= n
        dipep /= max(n - 1, 1)

        # Physicochemical global + segmented (N-term, middle, C-term) features
        thirds = np.array_split(hydro, 3)
        c_thirds = np.array_split(charge, 3)
        global_feats = np.array(
            [
                np.log1p(n) / 8.0,
                hydro.mean(),
                hydro.std(),
                charge.mean(),
                charge.std(),
                np.mean([float(t.mean()) for t in thirds if len(t) > 0]),
                float(thirds[0].mean()) if len(thirds[0]) > 0 else 0.0,
                float(thirds[-1].mean()) if len(thirds[-1]) > 0 else 0.0,
                float(c_thirds[0].mean()) if len(c_thirds[0]) > 0 else 0.0,
                float(c_thirds[-1].mean()) if len(c_thirds[-1]) > 0 else 0.0,
                sum(1 for c in seq if c in AA_POLAR) / n,
                sum(1 for c in seq if c in AA_ALIPHATIC) / n,
                sum(1 for c in seq if c in AA_AROMATIC) / n,
                sum(1 for c in seq if c in AA_TINY) / n,
                sum(1 for c in seq if c in AA_SMALL) / n,
                # Autocorrelation at lags 1..4 (captures alpha-helix periodicity ~3.6)
                float(np.mean(hydro[:-1] * hydro[1:])) if n > 1 else 0.0,
                float(np.mean(hydro[:-2] * hydro[2:])) if n > 2 else 0.0,
                float(np.mean(hydro[:-3] * hydro[3:])) if n > 3 else 0.0,
                float(np.mean(hydro[:-4] * hydro[4:])) if n > 4 else 0.0,
                sum(1 for c in seq if c == "P") / n,
            ],
            dtype=np.float32,
        )
        proj_dipep = dipep @ self._proj
        raw = np.concatenate([aa_comp, global_feats, proj_dipep[: max(0, self.embedding_dim - 40)]])
        if len(raw) < self.embedding_dim:
            raw = np.pad(raw, (0, self.embedding_dim - len(raw)))
        vec = raw[: self.embedding_dim].astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-8 else vec

    def embed_one(self, sequence: str) -> np.ndarray:
        seq = sequence.strip().upper()
        cpath = self._cache_path(seq)
        if cpath and cpath.exists():
            return np.load(cpath)

        if self._hf_model is not None and self._hf_tokenizer is not None:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._hf_model.to(device)
            with torch.no_grad():
                toks = self._hf_tokenizer(seq, return_tensors="pt", truncation=True, max_length=1022)
                toks = {k: v.to(device) for k, v in toks.items()}
                out = self._hf_model(**toks).last_hidden_state.squeeze(0)
                vec = out[1:-1].mean(dim=0).cpu().numpy().astype(np.float32)
                vec = vec / (float(np.linalg.norm(vec)) + 1e-8)
        else:
            vec = self._biophysical_embed(seq)

        if cpath:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            np.save(cpath, vec)
        return vec

    def embed_batch(self, sequences: list[str]) -> np.ndarray:
        if not sequences:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        return np.vstack([self.embed_one(s) for s in sequences]).astype(np.float32)

    def metadata(self) -> dict[str, Any]:
        return {
            "active_model_id": self.active_model_id,
            "requested_provider": self.provider,
            "esm2_loaded": self._hf_model is not None,
            "embedding_dim": self.embedding_dim,
            "cache_dir": str(self.cache_dir) if self.cache_dir else None,
        }


def analyze_pdb_text(
    pdb_text: str,
    *,
    contact_cutoff_angstrom: float = 8.0,
    source_provenance: str | None = None,
) -> dict[str, Any]:
    """Parse PDB coordinate text with Bio.PDB and compute structure quality & contact map."""
    import re
    from Bio.PDB import PDBParser

    resolution_angstrom: float | None = None
    for line in pdb_text.splitlines():
        if line.startswith("REMARK   2 RESOLUTION."):
            m = re.search(r"(\d+\.\d+)\s*ANGSTROM", line.upper())
            if m:
                resolution_angstrom = float(m.group(1))
            break

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", io.StringIO(pdb_text))
    coords: list[np.ndarray] = []
    residues: list[dict[str, Any]] = []
    bfactors: list[float] = []
    chain_resseqs: dict[str, list[int]] = {}
    for model in structure:
        for chain in model:
            for res in chain:
                if "CA" in res:
                    ca = res["CA"]
                    resseq = int(res.id[1])
                    coords.append(np.asarray(ca.get_coord(), dtype=np.float64))
                    bfactors.append(float(ca.get_bfactor()))
                    chain_resseqs.setdefault(chain.id, []).append(resseq)
                    residues.append(
                        {"chain": chain.id, "resseq": resseq, "resname": res.get_resname()}
                    )
        break  # first model only

    n = len(coords)
    if n == 0:
        return {
            "n_residues": 0,
            "radius_of_gyration": 0.0,
            "n_contacts": 0,
            "mean_bfactor": 0.0,
            "quality_flags": ["empty_structure"],
            "source_provenance": source_provenance or "unspecified",
        }

    missing_gaps = 0
    for seqs in chain_resseqs.values():
        seqs_s = sorted(seqs)
        for a, b in zip(seqs_s, seqs_s[1:]):
            if b - a > 1:
                missing_gaps += 1

    bf_arr = np.asarray(bfactors, dtype=np.float64)
    high_bf_frac = float(np.mean(bf_arr > 60.0))
    quality_flags: list[str] = []
    if resolution_angstrom is not None and resolution_angstrom > 3.0:
        quality_flags.append("low_resolution_gt_3A")
    if high_bf_frac > 0.25:
        quality_flags.append("high_flexibility_bfactor_gt_60")
    if missing_gaps > 0:
        quality_flags.append(f"chain_gaps_detected_{missing_gaps}")

    arr = np.vstack(coords)
    centroid = arr.mean(axis=0)
    rg = float(np.sqrt(np.mean(np.sum((arr - centroid) ** 2, axis=1))))
    diffs = arr[:, None, :] - arr[None, :, :]
    dists = np.sqrt(np.sum(diffs**2, axis=-1))
    upper = np.triu(np.ones((n, n), dtype=bool), k=2)
    contacts = int(np.sum((dists <= contact_cutoff_angstrom) & upper))
    contact_counts = np.sum((dists <= contact_cutoff_angstrom) & (dists > 0), axis=1)
    top_hubs = np.argsort(-contact_counts)[: min(5, n)]
    return {
        "n_residues": n,
        "n_chains": len(chain_resseqs),
        "chain_ids": sorted(chain_resseqs.keys()),
        "resolution_angstrom": resolution_angstrom,
        "missing_residue_gaps": missing_gaps,
        "high_bfactor_fraction": round(high_bf_frac, 4),
        "quality_flags": quality_flags,
        "quality_pass": resolution_angstrom is None or resolution_angstrom <= 3.5,
        "source_provenance": source_provenance or "unspecified",
        "radius_of_gyration": round(rg, 3),
        "n_contacts": contacts,
        "contact_density": round(contacts / max(n, 1), 3),
        "mean_bfactor": round(float(np.mean(bfactors)), 3),
        "candidate_buried_or_pocket_residues": [
            {**residues[int(i)], "contact_count": int(contact_counts[int(i)])} for i in top_hubs
        ],
    }
