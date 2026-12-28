"""Engine 01 — Genome & Evolution Intelligence Engine."""

from __future__ import annotations

import json
from pathlib import Path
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
    GenomicVariant,
    UncertaintyEstimate,
)
from engines.genome_engine.embeddings import DNASequenceEncoder, kmer_tokenize
from engines.genome_engine.evolution import pairwise_k2p_matrix, shannon_conservation, upgma_newick
from engines.genome_engine.variants import (
    apply_cds_mutation,
    normalize_variant,
    parse_vcf_text,
)
from models.genome.variant_classifier import VariantImpactClassifier

DEFAULT_CDS_FIXTURE = Path(__file__).resolve().parents[2] / "data" / "external" / "reference_cds.json"


def load_reference_cds_fixture(path: str | Path = DEFAULT_CDS_FIXTURE) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class GenomeEvolutionEngine(BaseBiologicalEngine):
    """DNA sequence representation, variant annotation, mutation simulation, and evolution analysis."""

    name = "genome_engine"
    version = "0.3.0"
    scale = BiologicalScale.GENOME
    supported_tasks = (
        "embed",
        "annotate_variant",
        "parse_vcf",
        "conservation",
        "phylogeny",
        "analyze",
    )

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        eng_cfg = self.config.get("engine", self.config)
        fm_cfg = eng_cfg.get("foundation_model", {})
        self.encoder = DNASequenceEncoder(
            kmer_size=int(eng_cfg.get("kmer_size", 4)),
            embedding_dim=int(eng_cfg.get("embedding_dim", 64)),
            huggingface_id=fm_cfg.get("huggingface_id", "zhihan1996/DNABERT-2-117M"),
            use_pretrained_if_cached=bool(fm_cfg.get("use_pretrained_if_cached", False)),
        )
        self.classifier = VariantImpactClassifier()

    def run(self, request: EngineInput) -> EngineOutput:
        task = request.task
        payload = request.payload
        warnings: list[str] = []
        evidence: list[EvidenceRecord] = []
        dataset_ids: list[str] = []
        uncertainty: UncertaintyEstimate | None = None

        if task == "embed":
            seq = payload["sequence"]
            k = int(payload.get("kmer_size", self.encoder.kmer_size))
            emb = self.encoder.embed_one(seq)
            results = {
                "sequence_length": len(seq.strip()),
                "n_kmers": len(kmer_tokenize(seq, k)),
                "embedding_dim": int(len(emb)),
                "embedding": [round(float(x), 5) for x in emb],
                "encoder": self.encoder.metadata(),
            }
            evidence.append(
                EvidenceRecord(
                    source=self.encoder.active_model_id,
                    evidence_level=EvidenceLevel.MODEL_PREDICTION,
                    description=f"Encoded DNA sequence of length {results['sequence_length']}.",
                )
            )

        elif task in {"annotate_variant", "analyze"}:
            cds = payload.get("cds_seq")
            gene = (payload.get("gene") or "KRAS").upper()
            protein_id = payload.get("protein_id")
            cds_pos = payload.get("cds_pos")
            ref = payload.get("ref")
            alt = payload.get("alt")
            conservation_score = float(payload.get("conservation_score", 0.72))

            if not cds:
                fixture = load_reference_cds_fixture()
                rec = fixture["transcripts"].get(gene)
                if not rec:
                    raise DataValidationError(
                        f"CDS sequence not supplied and gene '{gene}' not found in reference CDS fixture."
                    )
                cds = rec["cds"]
                protein_id = protein_id or rec["protein_id"]
                dataset_ids.append(fixture["dataset_id"])
                if cds_pos is None or ref is None or alt is None:
                    default_v = rec["example_variant"]
                    cds_pos = default_v["cds_pos"]
                    ref = default_v["ref"]
                    alt = default_v["alt"]
                    warnings.append(f"No variant specified; analyzing canonical example {gene} {default_v['label']}.")

            ann = apply_cds_mutation(cds, int(cds_pos), str(ref), str(alt))
            impact = self.classifier.predict_impact(ann, conservation_score=conservation_score)
            wt_emb = self.encoder.embed_one(cds)
            mut_emb = self.encoder.embed_one(ann["mutated_cds"])
            cos_shift = float(
                1.0 - np.dot(wt_emb, mut_emb) / (np.linalg.norm(wt_emb) * np.linalg.norm(mut_emb) + 1e-8)
            )
            ann_public = {k: v for k, v in ann.items() if k not in {"mutated_cds", "wt_protein_seq", "alt_protein_seq"}}
            results = {
                "gene": gene,
                "protein_id": protein_id,
                "variant_annotation": ann_public,
                "impact_prediction": impact,
                "dna_embedding_cosine_shift": round(cos_shift, 6),
                "wt_protein_seq": ann["wt_protein_seq"],
                "alt_protein_seq": ann["alt_protein_seq"],
            }
            prob = impact["functional_impact_probability"]
            uncertainty = UncertaintyEstimate(
                mean=prob,
                std=0.15,
                ci_lower=round(max(0.0, prob - 0.29), 4),
                ci_upper=round(min(1.0, prob + 0.29), 4),
                confidence=0.65,
                method="interpretable_prior_formula",
                notes="Functional impact probability is distinct from ACMG clinical pathogenicity.",
            )
            evidence.append(
                EvidenceRecord(
                    source="genome_engine.cds_annotation",
                    evidence_level=EvidenceLevel.MODEL_PREDICTION,
                    description=(
                        f"{gene} {ann['hgvs_c']} ({ann['hgvs_p']}): {ann['consequence']}, "
                        f"Grantham={ann['grantham_distance']}, impact_prob={prob}."
                    ),
                    score=prob,
                )
            )

        elif task == "parse_vcf":
            variants = parse_vcf_text(payload["vcf_text"])
            results = {
                "n_variants": len(variants),
                "variants": [
                    {**v.model_dump(), "canonical_id": v.canonical_id} for v in variants
                ],
            }
            evidence.append(
                EvidenceRecord(
                    source="genome_engine.vcf_parser",
                    evidence_level=EvidenceLevel.DATABASE_CURATED,
                    description=f"Parsed and normalized {len(variants)} VCF variants.",
                )
            )

        elif task == "conservation":
            aligned = payload["aligned_sequences"]
            results = shannon_conservation(aligned)
            evidence.append(
                EvidenceRecord(
                    source="genome_engine.shannon_entropy",
                    evidence_level=EvidenceLevel.PHYSICS_SIMULATION,
                    description=f"Computed Shannon conservation across {len(aligned)} aligned sequences.",
                )
            )

        elif task == "phylogeny":
            names = payload["names"]
            aligned = payload["aligned_sequences"]
            dist = pairwise_k2p_matrix(names, aligned)
            tree = upgma_newick(names, dist["matrix"])
            results = {"distance_matrix": dist, "newick_tree": tree}
            evidence.append(
                EvidenceRecord(
                    source="genome_engine.k2p_upgma",
                    evidence_level=EvidenceLevel.PHYSICS_SIMULATION,
                    description=f"Constructed K2P distance matrix and UPGMA tree for {len(names)} taxa.",
                )
            )

        else:
            raise DataValidationError(
                f"Unsupported task '{task}' for {self.name}. Supported: {self.supported_tasks}"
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
                model_id=self.encoder.active_model_id,
                dataset_ids=dataset_ids,
                parameters={"task": task},
            ),
            warnings=warnings,
        )
