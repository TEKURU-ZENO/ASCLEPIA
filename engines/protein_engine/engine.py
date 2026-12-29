"""Engine 02 — Protein Intelligence Engine."""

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
    UncertaintyEstimate,
)
from engines.protein_engine.embeddings import ProteinEmbeddingExtractor, analyze_pdb_text
from engines.protein_engine.ppi import build_ppi_graph, train_and_evaluate_ppi
from engines.protein_engine.sequences import (
    AA_CHARGE_PH74,
    AA_MASS,
    KD_HYDROPATHY,
    normalize_protein_id,
    validate_sequence,
)

DEFAULT_FIXTURE = Path(__file__).resolve().parents[2] / "data" / "external" / "reference_proteins.json"
REAL_UNIPROT = Path(__file__).resolve().parents[2] / "data" / "raw" / "real_world" / "uniprot_human_signaling.json"
REAL_STRING = Path(__file__).resolve().parents[2] / "data" / "raw" / "real_world" / "string_human_ppi_700.json"


def load_reference_protein_fixture(path: str | Path = DEFAULT_FIXTURE, *, prefer_real: bool = False) -> dict[str, Any]:
    if prefer_real and REAL_UNIPROT.exists() and REAL_STRING.exists():
        up = json.loads(REAL_UNIPROT.read_text(encoding="utf-8"))
        st = json.loads(REAL_STRING.read_text(encoding="utf-8"))
        return {
            "dataset_id": "uniprot_string_human_80_816",
            "is_reference_fixture": False,
            "proteins": up["proteins"],
            "interactions": [[e["source_uniprot"], e["target_uniprot"], float(e["combined_score"])] for e in st["edges"]],
        }
    return json.loads(Path(path).read_text(encoding="utf-8"))


def estimate_mutation_stability_delta(wt_seq: str, position_1idx: int, alt_aa: str) -> dict[str, Any]:
    """Biophysical proxy for mutation-induced protein effect (NOT a clinical label).

    Combines Kyte-Doolittle hydropathy delta, charge reversal, side-chain mass shift,
    and proline/glycine helix-breaking propensity.
    """
    wt = wt_seq.strip().upper()
    idx = position_1idx - 1
    if idx < 0 or idx >= len(wt):
        raise DataValidationError(
            f"Mutation position {position_1idx} out of range for sequence length {len(wt)}"
        )
    ref_aa = wt[idx]
    alt = alt_aa.strip().upper()
    if ref_aa == alt:
        return {
            "ref_aa": ref_aa,
            "alt_aa": alt,
            "position": position_1idx,
            "ddg_proxy_kcal_mol": 0.0,
            "effect_class": "neutral_synonymous",
            "confidence": 0.85,
        }
    d_hydro = abs(KD_HYDROPATHY.get(alt, 0.0) - KD_HYDROPATHY.get(ref_aa, 0.0))
    d_charge = abs(AA_CHARGE_PH74.get(alt, 0.0) - AA_CHARGE_PH74.get(ref_aa, 0.0))
    d_mass = abs(AA_MASS.get(alt, 110.0) - AA_MASS.get(ref_aa, 110.0)) / 100.0
    pg_penalty = 0.8 if (ref_aa in "PG" or alt in "PG") else 0.0
    # Positive ddG proxy = predicted destabilization / biophysical perturbation
    ddg_proxy = 0.35 * d_hydro + 0.75 * d_charge + 0.55 * d_mass + pg_penalty
    if ddg_proxy >= 1.5:
        cls = "strongly_perturbing"
    elif ddg_proxy >= 0.7:
        cls = "moderately_perturbing"
    else:
        cls = "mild_or_neutral"
    return {
        "ref_aa": ref_aa,
        "alt_aa": alt,
        "position": position_1idx,
        "delta_hydropathy": round(d_hydro, 3),
        "delta_charge": round(d_charge, 3),
        "delta_mass_da": round(d_mass * 100.0, 2),
        "ddg_proxy_kcal_mol": round(ddg_proxy, 3),
        "effect_class": cls,
        "confidence": 0.55,
    }


class ProteinIntelligenceEngine(BaseBiologicalEngine):
    """Sequence representation, structural analysis, mutation stability proxy, and PPI GNN."""

    name = "protein_engine"
    version = "0.2.0"
    scale = BiologicalScale.PROTEOME
    supported_tasks = (
        "embed",
        "qc",
        "ppi_train_eval",
        "predict_ppi_calibrated",
        "mutation_effect",
        "structure_analysis",
        "analyze",
    )

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        eng_cfg = self.config.get("engine", self.config)
        fm_cfg = eng_cfg.get("foundation_model", {})
        self.requested_provider = fm_cfg.get("provider", "local_biophysical_spectral")
        self.extractor = ProteinEmbeddingExtractor(
            embedding_dim=int(eng_cfg.get("embedding_dim", 128)),
            provider=self.requested_provider,
            huggingface_id=fm_cfg.get("huggingface_id", "facebook/esm2_t33_650M_UR50D"),
            use_pretrained_if_cached=bool(fm_cfg.get("use_pretrained_if_cached", False)),
            cache_dir=fm_cfg.get("cache_dir"),
        )

    def run(self, request: EngineInput) -> EngineOutput:
        task = request.task
        payload = request.payload
        warnings: list[str] = []
        evidence: list[EvidenceRecord] = []
        results: dict[str, Any] = {}
        uncertainty: UncertaintyEstimate | None = None
        dataset_ids: list[str] = []

        if task == "qc":
            seq = payload["sequence"]
            pid = normalize_protein_id(payload.get("protein_id", "UNKNOWN"))
            qc = validate_sequence(seq)
            results = {"protein_id": pid, "qc": qc}
            evidence.append(
                EvidenceRecord(
                    source="protein_engine.qc",
                    evidence_level=EvidenceLevel.MODEL_PREDICTION,
                    description=f"Biophysical QC computed for {pid} (len={qc['length']}).",
                )
            )

        elif task == "embed":
            proteins = payload.get("proteins")
            if not proteins:
                fixture = load_reference_protein_fixture()
                proteins = fixture["proteins"]
                dataset_ids.append(fixture["dataset_id"])
                warnings.append("Using built-in reference protein fixture (not full UniProt).")
            ids = [normalize_protein_id(p["protein_id"]) for p in proteins]
            seqs = [validate_sequence(p["sequence"])["sequence"] for p in proteins]
            embs = self.extractor.embed_batch(seqs)
            results = {
                "protein_ids": ids,
                "embedding_dim": int(embs.shape[1]),
                "encoder": self.extractor.metadata(),
                "embeddings": {pid: [round(float(x), 5) for x in embs[i]] for i, pid in enumerate(ids)},
            }
            evidence.append(
                EvidenceRecord(
                    source=self.extractor.active_model_id,
                    evidence_level=EvidenceLevel.MODEL_PREDICTION,
                    description=f"Computed embeddings for {len(ids)} proteins.",
                )
            )

        elif task == "predict_ppi_calibrated":
            from engines.protein_engine.calibrated_ppi import CalibratedPPIPredictor

            pa = str(payload["protein_a"])
            pb = str(payload["protein_b"])
            if not hasattr(self, "_calibrated_ppi"):
                self._calibrated_ppi = CalibratedPPIPredictor()
            results = self._calibrated_ppi.predict_pair(pa, pb)
            evidence.append(
                EvidenceRecord(
                    source=results.get("embedding_model", "protein_engine.calibrated_ppi"),
                    evidence_level=EvidenceLevel.MODEL_PREDICTION if results.get("calibrated_probability") is not None else EvidenceLevel.HYPOTHESIS,
                    description=f"Calibrated PPI query ({pa}, {pb}): status={results['status']}, prob={results.get('calibrated_probability')}.",
                    score=results.get("calibrated_probability"),
                )
            )

        elif task == "ppi_train_eval":
            proteins = payload.get("proteins")
            interactions = payload.get("interactions")
            if not proteins or not interactions:
                fixture = load_reference_protein_fixture()
                proteins = fixture["proteins"]
                interactions = fixture["interactions"]
                dataset_ids.append(fixture["dataset_id"])
                warnings.append(
                    "Using built-in minimal reference PPI fixture for offline benchmarking."
                )
            ids = [normalize_protein_id(p["protein_id"]) for p in proteins]
            seqs = [validate_sequence(p["sequence"])["sequence"] for p in proteins]
            embs = self.extractor.embed_batch(seqs)
            edges = [(normalize_protein_id(e[0]), normalize_protein_id(e[1]), float(e[2])) for e in interactions]
            data, graph, _ = build_ppi_graph(ids, embs, edges)
            ppi_cfg = self.config.get("engine", self.config).get("ppi", {})
            arch = payload.get("architecture", ppi_cfg.get("architecture", "graphsage"))
            eval_out = train_and_evaluate_ppi(
                data,
                architecture=arch,
                hidden_dim=int(payload.get("hidden_dim", ppi_cfg.get("hidden_dim", 64))),
                epochs=int(payload.get("epochs", ppi_cfg.get("epochs", 60))),
                learning_rate=float(payload.get("learning_rate", ppi_cfg.get("learning_rate", 0.005))),
                seed=request.seed,
            )
            eval_out.pop("model", None)
            eval_out["graph_summary"] = {
                "n_nodes": graph.number_of_nodes(),
                "n_edges": graph.number_of_edges(),
                "nodes": list(graph.nodes()),
                "edges": [
                    {"source": u, "target": v, "weight": float(d.get("weight", 1.0))}
                    for u, v, d in graph.edges(data=True)
                ],
            }
            results = eval_out
            roc = eval_out["gnn_metrics"]["roc_auc"]
            ci = eval_out["gnn_metrics"]["roc_auc_ci95"]
            uncertainty = UncertaintyEstimate(
                mean=roc, ci_lower=ci[0], ci_upper=ci[1], confidence=0.6, method="bootstrap_200"
            )
            evidence.append(
                EvidenceRecord(
                    source=f"protein_engine.{arch}_ppi",
                    evidence_level=EvidenceLevel.MODEL_PREDICTION,
                    description=f"Node-disjoint PPI link prediction ROC-AUC={roc} (95% CI {ci}).",
                    score=roc,
                )
            )

        elif task == "mutation_effect":
            seq = payload.get("sequence")
            pid = normalize_protein_id(payload.get("protein_id", "UNKNOWN"))
            if not seq:
                fixture = load_reference_protein_fixture()
                match = next(
                    (
                        p
                        for p in fixture["proteins"]
                        if p["protein_id"] == pid or p.get("gene_symbol", "").upper() == pid
                    ),
                    None,
                )
                if not match:
                    raise DataValidationError(f"Sequence not supplied and protein '{pid}' not in fixture.")
                seq = match["sequence"]
                pid = match["protein_id"]
                dataset_ids.append(fixture["dataset_id"])
            pos = int(payload["position"])
            alt_aa = payload["alt_aa"]
            eff = estimate_mutation_stability_delta(seq, pos, alt_aa)
            wt_emb = self.extractor.embed_one(seq)
            mut_seq = seq[: pos - 1] + alt_aa.upper() + seq[pos:]
            mut_emb = self.extractor.embed_one(mut_seq)
            cos_sim = float(
                np.dot(wt_emb, mut_emb) / (np.linalg.norm(wt_emb) * np.linalg.norm(mut_emb) + 1e-8)
            )
            results = {
                "protein_id": pid,
                **eff,
                "embedding_cosine_shift": round(1.0 - cos_sim, 6),
                "encoder": self.extractor.active_model_id,
            }
            uncertainty = UncertaintyEstimate(
                mean=eff["ddg_proxy_kcal_mol"],
                std=0.35,
                ci_lower=round(max(0.0, eff["ddg_proxy_kcal_mol"] - 0.69), 3),
                ci_upper=round(eff["ddg_proxy_kcal_mol"] + 0.69, 3),
                confidence=eff["confidence"],
                method="biophysical_proxy_heuristic",
                notes="Proxy score; not a substitute for FoldX/ddG wet-lab measurement.",
            )
            evidence.append(
                EvidenceRecord(
                    source="protein_engine.biophysical_ddg_proxy",
                    evidence_level=EvidenceLevel.MODEL_PREDICTION,
                    description=(
                        f"{pid} {eff['ref_aa']}{pos}{eff['alt_aa']} predicted "
                        f"{eff['effect_class']} (proxy ddG={eff['ddg_proxy_kcal_mol']})."
                    ),
                    score=eff["ddg_proxy_kcal_mol"],
                )
            )
            warnings.append(
                "Biophysical stability proxy is heuristic; verify with structural ddG tools or experiments."
            )

        elif task == "structure_analysis":
            pdb_text = payload["pdb_text"]
            cutoff = float(payload.get("contact_cutoff_angstrom", 8.0))
            results = analyze_pdb_text(pdb_text, contact_cutoff_angstrom=cutoff)
            evidence.append(
                EvidenceRecord(
                    source="Bio.PDB",
                    evidence_level=EvidenceLevel.PHYSICS_SIMULATION,
                    description=f"Parsed {results['n_residues']} C-alpha residues from PDB structure.",
                )
            )

        elif task == "analyze":
            pid = normalize_protein_id(payload.get("protein_id", "P04637"))
            fixture = load_reference_protein_fixture()
            match = next(
                (
                    p
                    for p in fixture["proteins"]
                    if p["protein_id"] == pid or p.get("gene_symbol", "").upper() == pid
                ),
                None,
            )
            seq = payload.get("sequence") or (match["sequence"] if match else None)
            if not seq:
                raise DataValidationError(f"No sequence provided and '{pid}' not found in reference fixture.")
            if match:
                dataset_ids.append(fixture["dataset_id"])
            qc = validate_sequence(seq)
            emb = self.extractor.embed_one(qc["sequence"])
            partners = [
                {"partner": e[1] if e[0] == pid else e[0], "score": e[2]}
                for e in fixture["interactions"]
                if e[0] == pid or e[1] == pid
            ]
            results = {
                "protein_id": match["protein_id"] if match else pid,
                "gene_symbol": match.get("gene_symbol") if match else payload.get("gene_symbol"),
                "qc": {k: v for k, v in qc.items() if k != "sequence"},
                "embedding_norm": round(float(np.linalg.norm(emb)), 4),
                "embedding_dim": int(len(emb)),
                "encoder": self.extractor.active_model_id,
                "known_fixture_interactions": partners,
            }
            if payload.get("position") and payload.get("alt_aa"):
                results["mutation_effect"] = estimate_mutation_stability_delta(
                    qc["sequence"], int(payload["position"]), payload["alt_aa"]
                )
            evidence.append(
                EvidenceRecord(
                    source="protein_engine.analyze",
                    evidence_level=EvidenceLevel.MODEL_PREDICTION,
                    description=f"Protein analysis completed for {results['protein_id']}.",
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
                model_id=self.extractor.active_model_id,
                dataset_ids=dataset_ids,
                parameters={"task": task},
            ),
            warnings=warnings,
        )
