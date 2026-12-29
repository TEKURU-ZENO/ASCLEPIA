"""Engine 07 — System Integration & Cross-Scale Simulation Engine."""

from __future__ import annotations

from typing import Any

import numpy as np

from core.exceptions.errors import DataValidationError
from core.interfaces import BaseBiologicalEngine
from core.provenance.tracker import ProvenanceTracker
from core.schemas.contracts import (
    BiologicalScale,
    EngineInput,
    EngineOutput,
    EvidenceLevel,
    EvidenceRecord,
    ScaleTransition,
    TransitionStatus,
    UncertaintyEstimate,
)
from engines.cellular_engine import CellularSimulationEngine
from engines.genome_engine import GenomeEvolutionEngine
from engines.genome_engine.engine import load_reference_cds_fixture
from engines.multiomics_engine import MultiOmicsEngine
from engines.protein_engine import ProteinIntelligenceEngine
from engines.tissue_engine import SpatialTissueEngine
from knowledge_graph import BiologicalKnowledgeGraph, RelationType, build_reference_knowledge_graph


def propagate_uncertainty_mc(
    step_means: list[float],
    step_stds: list[float],
    *,
    n_samples: int = 200,
    seed: int = 42,
) -> UncertaintyEstimate:
    """Propagate multiplicative impact uncertainty across sequential biological scales via Monte Carlo."""
    if not step_means:
        return UncertaintyEstimate(mean=0.0, std=0.0, ci_lower=0.0, ci_upper=0.0, confidence=0.0, method="empty")
    rng = np.random.default_rng(seed)
    prod = np.ones(n_samples, dtype=np.float64)
    for m, s in zip(step_means, step_stds):
        draw = np.clip(rng.normal(loc=m, scale=max(s, 1e-4), size=n_samples), 0.0, 1.0)
        prod *= draw
    mean_v = float(np.mean(prod))
    std_v = float(np.std(prod))
    ci_l = float(np.percentile(prod, 2.5))
    ci_h = float(np.percentile(prod, 97.5))
    # Confidence attenuates with each additional scale hop
    conf = max(0.1, min(0.9, float(np.exp(-0.22 * (len(step_means) - 1)))))
    return UncertaintyEstimate(
        mean=round(mean_v, 4),
        std=round(std_v, 4),
        ci_lower=round(ci_l, 4),
        ci_upper=round(ci_h, 4),
        confidence=round(conf, 4),
        method=f"monte_carlo_{n_samples}_multiplicative",
        notes="Propagates uncertainty across supported transitions; stops on unsupported hops.",
    )


class IntegrationEngine(BaseBiologicalEngine):
    """Connects Engines 01-06 and the Knowledge Graph with explicit evidence-aware propagation."""

    name = "integration_engine"
    version = "0.9.0"
    scale = BiologicalScale.SYSTEM
    supported_tasks = ("mutation_to_phenotype", "drug_simulation", "simulate", "organism_extension", "organism_ogtt", "elasticnet_fusion", "flagship_variant_to_cell")

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        kg: BiologicalKnowledgeGraph | None = None,
        genome_engine: GenomeEvolutionEngine | None = None,
        protein_engine: ProteinIntelligenceEngine | None = None,
        cellular_engine: CellularSimulationEngine | None = None,
        multiomics_engine: MultiOmicsEngine | None = None,
        tissue_engine: SpatialTissueEngine | None = None,
    ) -> None:
        super().__init__(config)
        self.kg = kg or build_reference_knowledge_graph()
        self.genome_engine = genome_engine or GenomeEvolutionEngine()
        self.protein_engine = protein_engine or ProteinIntelligenceEngine()
        self.cellular_engine = cellular_engine or CellularSimulationEngine()
        self.multiomics_engine = multiomics_engine or MultiOmicsEngine()
        self.tissue_engine = tissue_engine or SpatialTissueEngine()

    def run(self, request: EngineInput) -> EngineOutput:
        task = request.task
        if task in {"mutation_to_phenotype", "simulate"}:
            return self._run_mutation_to_phenotype(request)
        if task == "drug_simulation":
            return self._run_drug_simulation(request)
        if task == "elasticnet_fusion":
            from sklearn.linear_model import ElasticNet
            from sklearn.metrics import r2_score
            from sklearn.preprocessing import StandardScaler

            payload = request.payload
            Xc_tr = np.asarray(payload["cna_train"], dtype=np.float32)
            Xm_tr = np.asarray(payload["mrna_train"], dtype=np.float32)
            Y_tr = np.asarray(payload["target_train"], dtype=np.float32)
            Xc_te = np.asarray(payload["cna_test"], dtype=np.float32)
            Xm_te = np.asarray(payload["mrna_test"], dtype=np.float32)
            Y_te = np.asarray(payload["target_test"], dtype=np.float32)
            if Y_tr.ndim == 1:
                Y_tr = Y_tr[:, None]
                Y_te = Y_te[:, None]
            alpha = float(payload.get("alpha", 0.1))
            l1_ratio = float(payload.get("l1_ratio", 0.5))
            sc = StandardScaler().fit(np.hstack([Xc_tr, Xm_tr]))
            Xtr_s = sc.transform(np.hstack([Xc_tr, Xm_tr]))
            Xte_s = sc.transform(np.hstack([Xc_te, Xm_te]))
            preds = np.column_stack(
                [
                    ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=1500, random_state=request.seed)
                    .fit(Xtr_s, Y_tr[:, j])
                    .predict(Xte_s)
                    for j in range(Y_tr.shape[1])
                ]
            )
            r2s = [float(r2_score(Y_te[:, j], preds[:, j])) for j in range(Y_tr.shape[1])]
            return EngineOutput(
                engine_name=self.name,
                engine_version=self.version,
                scale=self.scale,
                task=task,
                results={
                    "model": "sparse_elasticnet_cna_mrna_fusion",
                    "alpha": alpha,
                    "l1_ratio": l1_ratio,
                    "n_targets": int(Y_tr.shape[1]),
                    "mean_r2": round(float(np.mean(r2s)), 4),
                    "median_r2": round(float(np.median(r2s)), 4),
                    "per_target_r2": [round(v, 4) for v in r2s],
                },
                evidence=[
                    EvidenceRecord(
                        source="integration_engine.elasticnet_fusion",
                        evidence_level=EvidenceLevel.MODEL_PREDICTION,
                        description=f"Sparse ElasticNet CNA+mRNA fusion across {Y_tr.shape[1]} targets: mean R2={np.mean(r2s):.4f}.",
                        score=round(float(np.mean(r2s)), 4),
                    )
                ],
                provenance=self.make_provenance(request, model_id="asclepia_elasticnet_cross_scale_v37"),
                in_silico_only=True,
                experimentally_validated=False,
            )
        if task == "flagship_variant_to_cell":
            from pipelines.flagship_variant_to_cell import run_flagship_variant_to_cell

            p = request.payload
            dag = run_flagship_variant_to_cell(
                gene=str(p.get("gene", "KRAS")),
                cds_pos=int(p.get("cds_pos", 35)),
                ref=str(p.get("ref", "G")),
                alt=str(p.get("alt", "A")),
                seed=request.seed,
                use_llr=bool(p.get("use_llr", False)),
                kg=self.kg,
                genome_engine=self.genome_engine,
                protein_engine=self.protein_engine,
                cellular_engine=self.cellular_engine,
            )
            return EngineOutput(
                engine_name=self.name,
                engine_version=self.version,
                scale=BiologicalScale.SYSTEM,
                task=task,
                results=dag.model_dump(),
                evidence=[
                    EvidenceRecord(
                        source="pipelines.flagship_variant_to_cell",
                        evidence_level=EvidenceLevel.MODEL_PREDICTION,
                        description=f"Flagship 1 executed {dag.supported_hop_count} supported hops; stopped at {dag.stopped_at_transition}.",
                    )
                ],
                provenance=self.make_provenance(request, model_id="flagship_1_variant_to_cell_v310"),
                in_silico_only=True,
                experimentally_validated=False,
            )
        if task == "organism_ogtt":
            from engines.organism_engine.physiology import simulate_ogtt_four_state

            res = simulate_ogtt_four_state(
                oral_glucose_dose_mg_dl=float(request.payload.get("oral_glucose_dose_mg_dl", 120.0)),
                k_abs_min=float(request.payload.get("k_abs_min", 0.035)),
                cytokine_level=float(request.payload.get("cytokine_level", 0.0)),
            )
            return EngineOutput(
                engine_name=self.name,
                engine_version=self.version,
                scale=BiologicalScale.ORGANISM,
                task=task,
                results=res,
                evidence=[
                    EvidenceRecord(
                        source="organism_engine.ogtt_four_state_ode",
                        evidence_level=EvidenceLevel.HYPOTHESIS,
                        description=f"4-state gut-absorption OGTT ODE peak glucose={res['summary']['peak_glucose_mg_dl']} mg/dL.",
                    )
                ],
                provenance=self.make_provenance(request, model_id=res["model"]),
                warnings=res["warnings"],
                in_silico_only=True,
                experimentally_validated=False,
            )
        if task == "organism_extension":
            from engines.organism_engine import simulate_glucose_insulin_inflammation

            res = simulate_glucose_insulin_inflammation(
                glucose_bolus_mg_dl=float(request.payload.get("glucose_bolus_mg_dl", 140.0)),
                cytokine_level=float(request.payload.get("cytokine_level", 0.0)),
            )
            return EngineOutput(
                engine_name=self.name,
                engine_version=self.version,
                scale=BiologicalScale.ORGANISM,
                task=task,
                results=res,
                evidence=[
                    EvidenceRecord(
                        source="organism_engine.bergman_minimal_ode",
                        evidence_level=EvidenceLevel.HYPOTHESIS,
                        description=f"Experimental Bergman minimal ODE peak glucose={res['summary']['peak_glucose_mg_dl']} mg/dL.",
                    )
                ],
                provenance=self.make_provenance(request, model_id=res["model"]),
                warnings=res["warnings"],
                in_silico_only=True,
                experimentally_validated=False,
            )
        raise DataValidationError(
            f"Unsupported task '{task}' for {self.name}. Supported: {self.supported_tasks}"
        )

    def _run_mutation_to_phenotype(self, request: EngineInput) -> EngineOutput:
        payload = request.payload
        gene = str(payload.get("gene", "KRAS")).upper()
        include_tissue = bool(payload.get("include_tissue", False))
        include_multiomics = bool(payload.get("include_multiomics", False))
        pt = ProvenanceTracker()
        transitions: list[ScaleTransition] = []
        evidence: list[EvidenceRecord] = []
        warnings: list[str] = []
        scale_outputs: dict[str, Any] = {}
        mc_means: list[float] = []
        mc_stds: list[float] = []

        # Step 1: Genome Engine
        cds_fixture = load_reference_cds_fixture()
        has_cds = bool(payload.get("cds_seq")) or (gene in cds_fixture["transcripts"])
        if not has_cds:
            # Explicit graceful stop — DO NOT hallucinate downstream consequences!
            transitions.append(
                ScaleTransition(
                    source_scale=BiologicalScale.GENOME,
                    target_scale=BiologicalScale.PROTEOME,
                    status=TransitionStatus.INSUFFICIENT_EVIDENCE,
                    reason=f"No reference CDS sequence available for gene '{gene}'. Pipeline halted safely.",
                    confidence=0.0,
                )
            )
            return EngineOutput(
                engine_name=self.name,
                engine_version=self.version,
                scale=self.scale,
                task=request.task,
                status="partial_insufficient_evidence",
                results={
                    "gene": gene,
                    "halted_at": "genome->proteome",
                    "scale_outputs": scale_outputs,
                    "transitions": [t.model_dump() for t in transitions],
                    "kg_neighbors": self.kg.neighbors(f"GENE:{gene}"),
                },
                uncertainty=UncertaintyEstimate(confidence=0.0, method="halted_missing_mapping"),
                evidence=[
                    EvidenceRecord(
                        source="integration_engine.evidence_gate",
                        evidence_level=EvidenceLevel.INSUFFICIENT,
                        description=f"Stopped cleanly: missing CDS mapping for '{gene}'.",
                    )
                ],
                provenance=self.make_provenance(request, parameters={"gene": gene, "halted": True}),
                warnings=[f"Insufficient genomic mapping evidence for '{gene}'; no downstream effects fabricated."],
            )

        g_in = EngineInput(
            task="annotate_variant",
            payload={
                "gene": gene,
                "cds_seq": payload.get("cds_seq"),
                "cds_pos": payload.get("cds_pos"),
                "ref": payload.get("ref"),
                "alt": payload.get("alt"),
            },
            seed=request.seed,
        )
        g_out = self.genome_engine.run(g_in)
        pt.record(
            step_name="genome_engine.annotate_variant",
            engine_name=g_out.engine_name,
            engine_version=g_out.engine_version,
            model_id=g_out.provenance.model_id,
            dataset_ids=g_out.provenance.dataset_ids,
            seed=request.seed,
            input_data=g_in.payload,
            run_id=g_out.provenance.run_id,
        )
        scale_outputs["genome"] = {
            k: v for k, v in g_out.results.items() if k not in {"wt_protein_seq", "alt_protein_seq"}
        }
        evidence.extend(g_out.evidence)
        warnings.extend(g_out.warnings)
        g_prob = float(g_out.results["impact_prediction"]["functional_impact_probability"])
        mc_means.append(g_prob)
        mc_stds.append(0.12)

        # Step 2: Genome -> Protein mapping
        ann = g_out.results["variant_annotation"]
        protein_id = g_out.results.get("protein_id")
        cds_offset = int(cds_fixture["transcripts"].get(gene, {}).get("cds_offset_codon", 0))
        prot_pos = int(ann["codon_position"]) + cds_offset
        alt_aa = ann["alt_aa"]

        if not protein_id or not alt_aa or alt_aa == "*":
            transitions.append(
                ScaleTransition(
                    source_scale=BiologicalScale.GENOME,
                    target_scale=BiologicalScale.PROTEOME,
                    status=TransitionStatus.PARTIAL if alt_aa == "*" else TransitionStatus.INSUFFICIENT_EVIDENCE,
                    mapping_method="cds_codon_translation",
                    confidence=0.8 if alt_aa == "*" else 0.0,
                    reason="Truncating variant (stop_gained) bypasses missense stability scoring."
                    if alt_aa == "*"
                    else "Missing UniProt protein mapping.",
                )
            )
            prot_effect_norm = 0.9 if alt_aa == "*" else 0.0
        else:
            p_in = EngineInput(
                task="mutation_effect",
                payload={"protein_id": protein_id, "position": prot_pos, "alt_aa": alt_aa},
                seed=request.seed,
            )
            p_out = self.protein_engine.run(p_in)
            pt.record(
                step_name="protein_engine.mutation_effect",
                engine_name=p_out.engine_name,
                engine_version=p_out.engine_version,
                model_id=p_out.provenance.model_id,
                dataset_ids=p_out.provenance.dataset_ids,
                seed=request.seed,
                parent_run_ids=[g_out.provenance.run_id],
                run_id=p_out.provenance.run_id,
            )
            scale_outputs["protein"] = p_out.results
            evidence.extend(p_out.evidence)
            warnings.extend(p_out.warnings)
            prot_effect_norm = min(1.0, float(p_out.results["ddg_proxy_kcal_mol"]) / 3.0)
            mc_means.append(prot_effect_norm)
            mc_stds.append(0.15)
            transitions.append(
                ScaleTransition(
                    source_scale=BiologicalScale.GENOME,
                    target_scale=BiologicalScale.PROTEOME,
                    status=TransitionStatus.SUPPORTED,
                    mapping_method=f"transcript_to_uniprot (offset={cds_offset})",
                    confidence=0.85,
                    reason=f"Mapped {gene} {ann['hgvs_c']} to {protein_id} pos {prot_pos}.",
                )
            )

        # Step 3: Knowledge Graph context (interactome & pathways)
        p_nid = f"PROTEIN:{protein_id}" if protein_id else f"GENE:{gene}"
        ppi_neighbors = self.kg.neighbors(p_nid, relation=RelationType.INTERACTS_WITH)
        pw_neighbors = self.kg.neighbors(p_nid, relation=RelationType.PARTICIPATES_IN)
        disease_neighbors = self.kg.neighbors(f"GENE:{gene}", relation=RelationType.ASSOCIATED_WITH)
        scale_outputs["knowledge_graph"] = {
            "entity": p_nid,
            "ppi_partners": [n["node"].get("name", n["node_id"]) for n in ppi_neighbors],
            "pathways": [n["node"].get("name", n["node_id"]) for n in pw_neighbors],
            "disease_associations": [n["node"].get("name", n["node_id"]) for n in disease_neighbors],
        }
        transitions.append(
            ScaleTransition(
                source_scale=BiologicalScale.PROTEOME,
                target_scale=BiologicalScale.CELL,
                status=TransitionStatus.SUPPORTED if pw_neighbors else TransitionStatus.INSUFFICIENT_EVIDENCE,
                mapping_method="knowledge_graph_pathway_lookup",
                confidence=0.75 if pw_neighbors else 0.0,
                reason="Linked protein to signaling pathway via KG." if pw_neighbors else "No pathway link in KG.",
            )
        )

        # Step 4: Cellular simulation (parameterized explicitly by gene & impact magnitude)
        ras_boost = round(0.8 * g_prob, 3) if gene in {"KRAS", "BRAF", "EGFR"} else 0.0
        p53_inh = round(max(0.05, 0.3 * (1.0 - 0.8 * g_prob)), 3) if gene == "TP53" else 0.3
        ko_genes = [gene] if gene in self.cellular_engine.model.genes else []
        c_in = EngineInput(
            task="simulate",
            payload={"knockout_genes": ko_genes, "ras_constitutive_boost": ras_boost, "p53_inhibition": p53_inh},
            seed=request.seed,
        )
        c_out = self.cellular_engine.run(c_in)
        pt.record(
            step_name="cellular_engine.simulate",
            engine_name=c_out.engine_name,
            engine_version=c_out.engine_version,
            model_id=c_out.provenance.model_id,
            seed=request.seed,
            parent_run_ids=[p_out.provenance.run_id] if "protein" in scale_outputs else [g_out.provenance.run_id],
            run_id=c_out.provenance.run_id,
        )
        scale_outputs["cellular"] = {
            k: v for k, v in c_out.results.items() if k != "ode_trajectories"
        }
        scale_outputs["cellular"]["ode_erk_delta"] = c_out.results["erk_activity_delta"]
        evidence.extend(c_out.evidence)
        mc_means.append(min(1.0, abs(float(c_out.results["erk_activity_delta"])) * 2.5 + 0.1))
        mc_stds.append(0.1)

        # Optional Step 5: Multi-omics evidence comparison
        if include_multiomics:
            mo_out = self.multiomics_engine.run(EngineInput(task="integrate", payload={"n_samples": 90, "epochs": 35}, seed=request.seed))
            scale_outputs["multiomics"] = {
                "poe_vae": mo_out.results["poe_vae"],
                "contrastive_retrieval": mo_out.results["contrastive_retrieval"],
            }
            warnings.extend(mo_out.warnings)
            transitions.append(
                ScaleTransition(
                    source_scale=BiologicalScale.CELL,
                    target_scale=BiologicalScale.MULTIOMICS,
                    status=TransitionStatus.PARTIAL,
                    mapping_method="cohort_representation_comparison",
                    confidence=0.45,
                    reason="Synthetic matched cohort provided contextual multi-omics structure only.",
                )
            )

        # Optional Step 6: Tissue spatial context
        if include_tissue:
            t_out = self.tissue_engine.run(EngineInput(task="analyze", payload={"grid_size": 8, "epochs": 40}, seed=request.seed))
            scale_outputs["tissue"] = {
                "spatial_gcn_test_accuracy": t_out.results["spatial_gcn_test_accuracy"],
                "top_lr_interactions": t_out.results["ligand_receptor_interactions"][:4],
                "domains": t_out.results["domains"],
            }
            warnings.extend(t_out.warnings)
            transitions.append(
                ScaleTransition(
                    source_scale=BiologicalScale.CELL,
                    target_scale=BiologicalScale.TISSUE,
                    status=TransitionStatus.PARTIAL,
                    mapping_method="spatial_niche_association",
                    confidence=0.4,
                    reason="Spatial context derived from reference grid; not patient-specific tissue.",
                )
            )

        # Explicit counterfactual causal check (do-intervention comparison on cellular ODE)
        cf_wt = self.cellular_engine.run(EngineInput(task="ode_simulate", payload={"ras_constitutive_boost": 0.0, "p53_inhibition": 0.3}, seed=request.seed))
        cf_erk_wt = cf_wt.results["steady_state"]["ERK_active"]
        cf_erk_mut = c_out.results["ode_perturbed_steady_state"]["ERK_active"]
        causal_check = {
            "intervention": f"do({gene}_perturbation)",
            "baseline_erk": cf_erk_wt,
            "intervened_erk": cf_erk_mut,
            "ate_erk_delta": round(cf_erk_mut - cf_erk_wt, 5),
            "caveat": "Counterfactual within ODE assumptions only; not empirical clinical causality.",
        }

        # Explicit Organism-level boundary (scientific honesty!)
        transitions.append(
            ScaleTransition(
                source_scale=BiologicalScale.TISSUE,
                target_scale=BiologicalScale.ORGANISM,
                status=TransitionStatus.UNSUPPORTED,
                mapping_method="none",
                confidence=0.0,
                reason="Organism-level physiological/clinical phenotype simulation is not implemented in ASCLEPIA v1.0.",
            )
        )

        uncertainty = propagate_uncertainty_mc(mc_means, mc_stds, seed=request.seed)
        return EngineOutput(
            engine_name=self.name,
            engine_version=self.version,
            scale=self.scale,
            task=request.task,
            results={
                "gene": gene,
                "variant_summary": f"{gene} {ann['hgvs_c']} ({ann['hgvs_p']})",
                "scale_outputs": scale_outputs,
                "causal_counterfactual": causal_check,
                "transitions": [t.model_dump() for t in transitions],
                "provenance_dag": pt.to_dict()["records"],
                "propagated_impact_score": uncertainty.mean,
            },
            uncertainty=uncertainty,
            evidence=evidence,
            provenance=self.make_provenance(
                request,
                model_id="asclepia_cross_scale_integrator_v0.9",
                dataset_ids=list(g_out.provenance.dataset_ids),
                parameters={"gene": gene, "include_tissue": include_tissue, "include_multiomics": include_multiomics},
            ),
            warnings=warnings,
        )

    def _run_drug_simulation(self, request: EngineInput) -> EngineOutput:
        drug = str(request.payload.get("drug", "trametinib")).lower()
        drug_nid = f"DRUG:{drug}"
        targets = self.kg.neighbors(drug_nid, relation=RelationType.TARGETS)
        if not targets:
            return EngineOutput(
                engine_name=self.name,
                engine_version=self.version,
                scale=self.scale,
                task="drug_simulation",
                status="partial_insufficient_evidence",
                results={"drug": drug, "targets": [], "reason": f"Drug '{drug}' not found in reference KG."},
                uncertainty=UncertaintyEstimate(confidence=0.0, method="missing_kg_target"),
                provenance=self.make_provenance(request, parameters={"drug": drug}),
                warnings=[f"No curated target mapping for '{drug}'."],
            )
        target_name = targets[0]["node"].get("name", targets[0]["node_id"])
        # Approximate pathway inhibition in ODE
        k_inh = 0.45 if "mek" in target_name.lower() or "trametinib" in drug else 0.55
        ode_wt = self.cellular_engine.run(EngineInput(task="ode_simulate", payload={"ras_constitutive_boost": 0.4}, seed=request.seed))
        ode_tx = self.cellular_engine.run(
            EngineInput(task="ode_simulate", payload={"ras_constitutive_boost": 0.4, "k_mek_act": 1.1 * (1.0 - k_inh)}, seed=request.seed)
        )
        delta_erk = round(ode_tx.results["steady_state"]["ERK_active"] - ode_wt.results["steady_state"]["ERK_active"], 5)
        return EngineOutput(
            engine_name=self.name,
            engine_version=self.version,
            scale=self.scale,
            task="drug_simulation",
            results={
                "drug": drug,
                "targets": [t["node"].get("name", t["node_id"]) for t in targets],
                "baseline_erk": ode_wt.results["steady_state"]["ERK_active"],
                "treated_erk": ode_tx.results["steady_state"]["ERK_active"],
                "erk_suppression_delta": delta_erk,
            },
            uncertainty=UncertaintyEstimate(
                mean=delta_erk, std=0.08, ci_lower=round(delta_erk - 0.16, 5), ci_upper=round(delta_erk + 0.16, 5),
                confidence=0.52, method="ode_inhibition_proxy",
            ),
            evidence=[
                EvidenceRecord(
                    source="integration_engine.drug_simulation",
                    evidence_level=EvidenceLevel.HYPOTHESIS,
                    description=f"In-silico target perturbation for {drug} -> ERK delta={delta_erk}.",
                    score=delta_erk,
                )
            ],
            provenance=self.make_provenance(request, parameters={"drug": drug}),
            warnings=["Drug response is an in-silico pathway perturbation hypothesis, not a clinical prediction."],
        )
