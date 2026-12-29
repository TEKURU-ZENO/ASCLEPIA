"""Engine 06 — Biological Design Engine (strictly in-silico computational research)."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np

from core.exceptions.errors import DataValidationError
from core.interfaces import BaseBiologicalEngine
from core.schemas.contracts import (
    BiologicalScale,
    EngineInput,
    EngineOutput,
    EvidenceLevel,
    EvidenceRecord,
    UncertaintyEstimate,
)
from engines.protein_engine.engine import ProteinIntelligenceEngine
from engines.protein_engine.sequences import CANONICAL_AA, validate_sequence
from models.generative.seq_vae import ProteinSequenceVAE, encode_sequence_onehot

AA_LIST = sorted(CANONICAL_AA)
OVERSIGHT_NOTICE = (
    "IN-SILICO RESEARCH ONLY: Generated candidates are NOT experimentally validated molecules. "
    "No binding, efficacy, or safety is claimed. Any wet-lab synthesis or testing requires "
    "qualified institutional biosafety and regulatory oversight."
)


def shannon_aa_entropy(seq: str) -> float:
    n = len(seq)
    if n == 0:
        return 0.0
    counts = Counter(seq)
    return float(-sum((c / n) * math.log2(c / n) for c in counts.values()))


def developability_profile(seq: str, *, preserved_motif: str | None = None) -> dict[str, Any]:
    """Compute interpretable biophysical validity and chemical liability checks."""
    qc = validate_sequence(seq, min_len=5, max_len=2000)
    s = qc["sequence"]
    import re

    deamidation_sites = s.count("NG") + s.count("NS")
    isomerization_sites = s.count("DG") + s.count("DS")
    clipping_sites = s.count("DP")
    nglyco_motifs = len(re.findall(r"N[^P][ST]", s))
    oxidation_sites = s.count("M")
    cys_count = s.count("C")
    entropy = shannon_aa_entropy(s)
    motif_ok = (preserved_motif.upper() in s) if preserved_motif else True

    # Simple multi-objective developability score in [0, 1]
    score = 1.0
    # Penalize extreme hydrophobicity (aggregation risk)
    score -= min(0.35, max(0.0, abs(qc["gravy"] + 0.3) - 0.5) * 0.25)
    # Penalize low sequence complexity (homopolymer-like repeats)
    score -= min(0.3, max(0.0, 2.8 - entropy) * 0.2)
    # Penalize chemical & antibody developability liabilities
    score -= min(0.2, deamidation_sites * 0.06)
    score -= min(0.12, isomerization_sites * 0.04)
    score -= min(0.08, clipping_sites * 0.04)
    score -= min(0.12, nglyco_motifs * 0.06)
    score -= min(0.15, (cys_count % 2) * 0.08)
    # Penalize missing required motif
    if not motif_ok:
        score -= 0.5
    score = max(0.0, min(1.0, score))

    return {
        "length": qc["length"],
        "gravy": qc["gravy"],
        "net_charge_ph74": qc["net_charge_ph74"],
        "molecular_weight_kda": qc["molecular_weight_kda"],
        "aromatic_fraction": qc["aromatic_fraction"],
        "shannon_entropy": round(entropy, 4),
        "deamidation_ng_ns_count": deamidation_sites,
        "isomerization_dg_ds_count": isomerization_sites,
        "clipping_dp_count": clipping_sites,
        "n_glycosylation_motifs": nglyco_motifs,
        "oxidation_met_count": oxidation_sites,
        "unpaired_cysteine_flag": bool(cys_count % 2 == 1),
        "motif_preserved": motif_ok,
        "developability_score": round(score, 4),
    }


def normalized_hamming_distance(a: str, b: str) -> float:
    L = max(len(a), len(b), 1)
    matches = sum(1 for x, y in zip(a, b) if x == y)
    return 1.0 - matches / L


class BiologicalDesignEngine(BaseBiologicalEngine):
    """Computational sequence generation, motif-preserving optimization, and independent ranking."""

    name = "design_engine"
    version = "0.7.0"
    scale = BiologicalScale.DESIGN
    supported_tasks = ("generate_candidates", "vae_generate", "evaluate", "analyze")

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        self.scorer_engine = ProteinIntelligenceEngine()

    def _adapter_status(self) -> dict[str, bool]:
        cfg = self.config.get("engine", self.config).get("adapters", {})
        return {
            "esm3_enabled": bool(cfg.get("esm3_enabled", False)),
            "proteinmpnn_enabled": bool(cfg.get("proteinmpnn_enabled", False)),
            "rfdiffusion_enabled": bool(cfg.get("rfdiffusion_enabled", False)),
            "local_evolutionary_optimizer": True,
            "local_sequence_vae": True,
        }

    def run(self, request: EngineInput) -> EngineOutput:
        task = request.task
        payload = request.payload
        if task not in self.supported_tasks:
            raise DataValidationError(
                f"Unsupported task '{task}' for {self.name}. Supported: {self.supported_tasks}"
            )

        warnings: list[str] = [OVERSIGHT_NOTICE]
        evidence: list[EvidenceRecord] = []
        rng = np.random.default_rng(request.seed)
        seed_seq = payload.get("seed_sequence", "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSY").upper()
        validate_sequence(seed_seq, min_len=5, max_len=1000)
        motif = payload.get("preserved_motif")
        if motif:
            motif = motif.upper()
            if motif not in seed_seq:
                warnings.append(f"Preserved motif '{motif}' was not present in seed sequence.")
        target_charge = payload.get("target_charge")

        seed_emb = self.scorer_engine.extractor.embed_one(seed_seq)

        def _score_candidate(seq: str) -> dict[str, Any]:
            prof = developability_profile(seq, preserved_motif=motif)
            emb = self.scorer_engine.extractor.embed_one(seq)
            sim = float(np.dot(seed_emb, emb) / (np.linalg.norm(seed_emb) * np.linalg.norm(emb) + 1e-8))
            charge_pen = 0.0
            if target_charge is not None:
                charge_pen = min(0.25, abs(prof["net_charge_ph74"] - float(target_charge)) * 0.03)
            # Balance developability with moderate novelty (preserve fold-family embedding similarity)
            novelty = normalized_hamming_distance(seed_seq, seq)
            composite = max(0.0, min(1.0, 0.65 * prof["developability_score"] + 0.35 * max(0.0, sim) - charge_pen))
            return {
                "sequence": seq,
                "novelty_vs_seed": round(novelty, 4),
                "embedding_cosine_to_seed": round(sim, 4),
                "composite_rank_score": round(composite, 4),
                "uncertainty_std": 0.14,
                "in_silico_only": True,
                "experimentally_validated": False,
                **prof,
            }

        if task == "evaluate":
            candidates_in = payload.get("candidates") or [seed_seq]
            scored = [_score_candidate(s.upper()) for s in candidates_in]
            scored.sort(key=lambda c: c["composite_rank_score"], reverse=True)
        elif task == "vae_generate":
            import torch
            import torch.nn.functional as F

            torch.manual_seed(request.seed)
            n_candidates = int(payload.get("n_candidates", 6))
            L = min(len(seed_seq), 64)
            trimmed_seed = seed_seq[:L]
            vae = ProteinSequenceVAE(seq_len=L, hidden_dim=48, latent_dim=12)
            opt = torch.optim.Adam(vae.parameters(), lr=0.015)
            train_seqs = [trimmed_seed]
            for _ in range(15):
                chars = list(trimmed_seed)
                for p in rng.choice(L, size=max(1, L // 10), replace=False):
                    chars[int(p)] = AA_LIST[int(rng.integers(0, len(AA_LIST)))]
                train_seqs.append("".join(chars))
            X_vae = torch.stack([encode_sequence_onehot(sq, L) for sq in train_seqs])
            vae.train()
            for _ in range(int(payload.get("epochs", 40))):
                opt.zero_grad()
                logits, mu, logvar = vae(X_vae)
                ce = F.cross_entropy(logits.view(-1, 20), X_vae.view(-1, 20).argmax(dim=-1))
                kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
                (ce + 0.05 * kl).backward()
                opt.step()
            sampled = vae.sample(n_samples=n_candidates, temperature=float(payload.get("temperature", 0.7)), seed=request.seed)
            scored = [_score_candidate(sq) for sq in sampled]
            scored.sort(key=lambda c: c["composite_rank_score"], reverse=True)
        else:
            n_candidates = int(payload.get("n_candidates", 6))
            generations = int(payload.get("generations", 10))
            mutation_rate = float(payload.get("mutation_rate", 0.12))
            locked = set()
            if motif and motif in seed_seq:
                start = seed_seq.index(motif)
                locked = set(range(start, start + len(motif)))

            mutable_positions = [i for i in range(len(seed_seq)) if i not in locked]
            pool: dict[str, dict[str, Any]] = {seed_seq: _score_candidate(seed_seq)}
            frontier = [seed_seq]
            for _ in range(generations):
                next_gen: list[str] = []
                for parent in frontier:
                    for _k in range(3):
                        chars = list(parent)
                        n_mut = max(1, int(round(len(mutable_positions) * mutation_rate)))
                        if mutable_positions:
                            pos_choices = rng.choice(
                                mutable_positions, size=min(n_mut, len(mutable_positions)), replace=False
                            )
                            for p in pos_choices:
                                chars[int(p)] = AA_LIST[int(rng.integers(0, len(AA_LIST)))]
                        child = "".join(chars)
                        if child not in pool:
                            pool[child] = _score_candidate(child)
                        next_gen.append(child)
                ranked_all = sorted(pool.values(), key=lambda c: c["composite_rank_score"], reverse=True)
                frontier = [r["sequence"] for r in ranked_all[: min(6, len(ranked_all))]]

            scored = [c for c in sorted(pool.values(), key=lambda c: c["composite_rank_score"], reverse=True) if c["sequence"] != seed_seq][:n_candidates]

        from engines.design_engine.esmfold_adapter import ESMFoldEvaluator

        esmfold_eval = ESMFoldEvaluator()
        scored = [
            {**c, "esmfold_check": esmfold_eval.evaluate_sequence(c["sequence"])}
            for c in scored
        ]
        # Compute pairwise diversity across returned candidates
        pair_dists = []
        for i in range(len(scored)):
            for j in range(i + 1, len(scored)):
                pair_dists.append(normalized_hamming_distance(scored[i]["sequence"], scored[j]["sequence"]))
        diversity = round(float(np.mean(pair_dists)), 4) if pair_dists else 0.0
        mean_nov = round(float(np.mean([c["novelty_vs_seed"] for c in scored])), 4) if scored else 0.0
        top_score = scored[0]["composite_rank_score"] if scored else 0.0

        results = {
            "seed_sequence": seed_seq,
            "preserved_motif": motif,
            "n_candidates": len(scored),
            "mean_novelty": mean_nov,
            "pairwise_diversity": diversity,
            "adapters": self._adapter_status(),
            "oversight_notice": OVERSIGHT_NOTICE,
            "candidates": scored,
        }
        uncertainty = UncertaintyEstimate(
            mean=top_score,
            std=0.14,
            ci_lower=round(max(0.0, top_score - 0.27), 4),
            ci_upper=round(min(1.0, top_score + 0.27), 4),
            confidence=0.45,
            method="heuristic_multiobjective_proxy",
            notes="In-silico ranking only; requires experimental validation.",
        )
        evidence.append(
            EvidenceRecord(
                source="design_engine.biophysical_optimizer",
                evidence_level=EvidenceLevel.HYPOTHESIS,
                description=(
                    f"Generated/ranked {len(scored)} in-silico candidates "
                    f"(top_score={top_score}, novelty={mean_nov}, diversity={diversity})."
                ),
                score=top_score,
            )
        )

        return EngineOutput(
            engine_name=self.name,
            engine_version=self.version,
            scale=self.scale,
            task=task,
            results=results,
            uncertainty=uncertainty,
            evidence=evidence,
            provenance=self.make_provenance(
                request,
                model_id="asclepia_evo_design_v0.7",
                parameters={"preserved_motif": motif, "seed": request.seed},
            ),
            warnings=warnings,
            in_silico_only=True,
            experimentally_validated=False,
        )
