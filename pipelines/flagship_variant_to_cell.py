"""Flagship 1 (v3.10.0) — Evidence-Gated Variant-to-Cellular Consequence Pipeline.

Executes a real, reproducible cross-scale transition chain:
  1. Genome -> Transcript   (Ensembl/reference CDS codon consequence)
  2. Transcript -> Protein  (exact residue coordinate check)
  3. Protein -> Sequence    (residue-specific ESM-2 650M LLR when cached + biophysical delta)
  4. Protein -> Structure   (cached crystal PDB local C-alpha contact count)
  5. Protein -> Interaction (KG v2.1 assay-stratified physical vs functional partners)
  6. Pathway -> Cell        (MAPK/p53 Hill-kinetic ODE perturbation)
  7. Cell -> Tissue         (explicitly INSUFFICIENT_EVIDENCE — no fabricated number!)
  8. Tissue -> Organism     (explicitly UNAVAILABLE — no fabricated number!)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from core.schemas.contracts import EngineInput
from core.schemas.transitions import (
    BiologicalTransition,
    CausalEvidenceTier,
    CrossScaleDAGReport,
    TransitionContractStatus,
)
from engines.cellular_engine import CellularSimulationEngine
from engines.genome_engine import GenomeEvolutionEngine
from engines.genome_engine.engine import load_reference_cds_fixture
from engines.protein_engine import ProteinIntelligenceEngine
from engines.protein_engine.embeddings import analyze_pdb_text
from knowledge_graph import BiologicalKnowledgeGraph, build_reference_knowledge_graph

ROOT = Path(__file__).resolve().parents[1]
PDB_MAP = {
    "KRAS": ROOT / "data" / "raw" / "real_world" / "pdb" / "KRAS_4OBE.pdb",
    "TP53": ROOT / "data" / "raw" / "real_world" / "pdb" / "TP53_1TUP.pdb",
    "BRAF": ROOT / "data" / "raw" / "real_world" / "pdb" / "BRAF_4MNF.pdb",
    "EGFR": ROOT / "data" / "raw" / "real_world" / "pdb" / "EGFR_1M17.pdb",
}


def run_flagship_variant_to_cell(
    *,
    gene: str = "KRAS",
    cds_pos: int = 35,
    ref: str = "G",
    alt: str = "A",
    seed: int = 42,
    use_llr: bool = False,
    kg: BiologicalKnowledgeGraph | None = None,
    genome_engine: GenomeEvolutionEngine | None = None,
    protein_engine: ProteinIntelligenceEngine | None = None,
    cellular_engine: CellularSimulationEngine | None = None,
) -> CrossScaleDAGReport:
    """Execute Flagship 1 end-to-end with strict refusal of unsupported transitions."""
    g_sym = gene.strip().upper()
    g_eng = genome_engine or GenomeEvolutionEngine()
    p_eng = protein_engine or ProteinIntelligenceEngine()
    c_eng = cellular_engine or CellularSimulationEngine()
    graph = kg or build_reference_knowledge_graph()

    transitions: list[BiologicalTransition] = []

    # 1. Genome -> Transcript consequence
    g_out = g_eng.run(EngineInput(task="annotate_variant", payload={"gene": g_sym, "cds_pos": cds_pos, "ref": ref, "alt": alt}, seed=seed))
    ann = g_out.results["variant_annotation"]
    protein_id = g_out.results.get("protein_id") or f"UNIPROT:{g_sym}"
    wt_seq = g_out.results["wt_protein_seq"]
    hgvs_p = ann["hgvs_p"]
    pos_aa = int(ann["codon_position"])
    alt_aa = str(ann["alt_aa"])

    transitions.append(
        BiologicalTransition(
            transition_id="genome_to_transcript",
            from_scale="genome",
            to_scale="transcript",
            input_entity=f"{g_sym}:{ann['hgvs_c']}",
            output_entity=f"{g_sym}:{hgvs_p}",
            status=TransitionContractStatus.SUPPORTED,
            causal_tier=CausalEvidenceTier.MECHANISTIC_SIMULATION,
            model_or_source="genome_engine.cds_annotation",
            numeric_effect=float(ann["grantham_distance"]) / 215.0,
            uncertainty_std=0.05,
            evidence_summary=f"Codon translation maps {g_sym} {ann['hgvs_c']} -> {hgvs_p} ({ann['consequence']}).",
            details={"consequence": ann["consequence"], "grantham_distance": ann["grantham_distance"]},
        )
    )

    # 2. Transcript -> Protein sequence mapping
    valid_pos = 1 <= pos_aa <= len(wt_seq)
    transitions.append(
        BiologicalTransition(
            transition_id="transcript_to_protein",
            from_scale="transcript",
            to_scale="protein",
            input_entity=f"{g_sym}:{hgvs_p}",
            output_entity=f"PROTEIN:{protein_id}",
            status=TransitionContractStatus.SUPPORTED if valid_pos else TransitionContractStatus.REJECTED,
            causal_tier=CausalEvidenceTier.MECHANISTIC_SIMULATION,
            model_or_source="canonical_cds_translation",
            numeric_effect=1.0 if valid_pos else None,
            uncertainty_std=0.02 if valid_pos else None,
            failure_reason=None if valid_pos else f"Residue position {pos_aa} out of range (len={len(wt_seq)}).",
            evidence_summary=f"Mapped to {protein_id} residue {pos_aa}/{len(wt_seq)}.",
        )
    )

    # 3. Protein -> Sequence stability/constraint effect (optional ESM-2 LLR + biophysical proxy)
    mut_out = p_eng.run(
        EngineInput(task="mutation_effect", payload={"sequence": wt_seq, "position": pos_aa, "alt_aa": alt_aa}, seed=seed)
    )
    ddg_proxy = float(mut_out.results["ddg_proxy_kcal_mol"])
    seq_details = dict(mut_out.results)
    seq_model = "protein_engine.biophysical_ddg_proxy"
    seq_score = min(1.0, ddg_proxy / 3.0)
    if use_llr and valid_pos and alt_aa != "*":
        llr_out = g_eng.run(
            EngineInput(task="score_missense_llr", payload={"wt_protein_seq": wt_seq, "position": pos_aa, "alt_aa": alt_aa}, seed=seed)
        )
        seq_details["esm2_llr"] = llr_out.results
        if llr_out.results.get("risk_score_sigmoid_neg_llr") is not None:
            seq_score = float(llr_out.results["risk_score_sigmoid_neg_llr"])
            seq_model = "facebook/esm2_t33_650M_UR50D_masked_marginal_llr"
    transitions.append(
        BiologicalTransition(
            transition_id="protein_to_sequence_effect",
            from_scale="protein",
            to_scale="molecular_effect",
            input_entity=f"PROTEIN:{protein_id}:{hgvs_p}",
            output_entity=f"EFFECT:{g_sym}:{hgvs_p}",
            status=TransitionContractStatus.SUPPORTED_WITH_ASSUMPTIONS,
            causal_tier=CausalEvidenceTier.PREDICTIVE_ASSOCIATION,
            model_or_source=seq_model,
            numeric_effect=round(seq_score, 4),
            uncertainty_std=0.12,
            assumptions=["Sequence constraint / biophysical proxy is distinct from direct experimental ddG or clinical pathogenicity."],
            evidence_summary=f"ddG_proxy={ddg_proxy:.3f} kcal/mol, normalized_effect={seq_score:.4f}.",
            details=seq_details,
        )
    )

    # 4. Protein -> Crystal PDB Structure Context
    pdb_p = PDB_MAP.get(g_sym)
    if pdb_p and pdb_p.exists():
        pdb_info = analyze_pdb_text(pdb_p.read_text(encoding="utf-8", errors="ignore"), source_provenance=f"RCSB_PDB:{pdb_p.stem.split('_')[1]}")
        transitions.append(
            BiologicalTransition(
                transition_id="protein_to_structure",
                from_scale="protein",
                to_scale="structure",
                input_entity=f"PROTEIN:{protein_id}",
                output_entity=f"PDB:{pdb_p.stem}",
                status=TransitionContractStatus.SUPPORTED_WITH_ASSUMPTIONS,
                causal_tier=CausalEvidenceTier.CORRELATION,
                model_or_source=f"Bio.PDB:{pdb_p.name}",
                numeric_effect=round(min(1.0, float(pdb_info.get("n_contacts", 0)) / 2500.0), 4),
                uncertainty_std=0.08,
                assumptions=["WT crystal structure context only; mutant side-chain repacking not executed locally."],
                evidence_summary=f"WT {pdb_p.name}: {pdb_info['n_residues']} residues, {pdb_info.get('n_contacts', 0)} C-alpha contacts.",
                details={k: v for k, v in pdb_info.items() if k != "contacts"},
            )
        )
    else:
        transitions.append(
            BiologicalTransition(
                transition_id="protein_to_structure",
                from_scale="protein",
                to_scale="structure",
                input_entity=f"PROTEIN:{protein_id}",
                output_entity=None,
                status=TransitionContractStatus.UNAVAILABLE,
                causal_tier=CausalEvidenceTier.CORRELATION,
                model_or_source="Bio.PDB",
                failure_reason=f"No local crystal PDB cached for {g_sym}.",
                evidence_summary="Refused numeric structural claim without structure file.",
            )
        )

    # 5. Protein -> Assay-Stratified Interaction Evidence (Physical vs Functional strictly separated!)
    p_nid = f"PROTEIN:{protein_id}"
    phys = graph.query_physical_interactions(p_nid)
    func = graph.query_functional_associations(p_nid)
    if phys or func:
        best_conf = float(phys[0]["confidence"]) if phys else float(func[0]["confidence"])
        transitions.append(
            BiologicalTransition(
                transition_id="protein_to_interaction",
                from_scale="protein",
                to_scale="interactome",
                input_entity=p_nid,
                output_entity=f"PARTNERS:{g_sym}",
                status=TransitionContractStatus.SUPPORTED if phys else TransitionContractStatus.SUPPORTED_WITH_ASSUMPTIONS,
                causal_tier=CausalEvidenceTier.CORRELATION,
                model_or_source="knowledge_graph_v2.1_assay_stratified",
                numeric_effect=round(best_conf, 4),
                uncertainty_std=0.10 if phys else 0.18,
                assumptions=[] if phys else ["Only functional associations found; no experimental physical interaction edges."],
                evidence_summary=f"Found {len(phys)} physical experimental edges and {len(func)} functional associations.",
                details={"n_physical_edges": len(phys), "n_functional_edges": len(func), "top_physical": phys[:5], "top_functional": func[:5]},
            )
        )
    else:
        transitions.append(
            BiologicalTransition(
                transition_id="protein_to_interaction",
                from_scale="protein",
                to_scale="interactome",
                input_entity=p_nid,
                output_entity=None,
                status=TransitionContractStatus.INSUFFICIENT_EVIDENCE,
                causal_tier=CausalEvidenceTier.CORRELATION,
                model_or_source="knowledge_graph_v2.1_assay_stratified",
                failure_reason=f"No interaction records present in KG for {p_nid}.",
                evidence_summary="Refused interaction claim due to missing KG evidence.",
            )
        )

    # 6. Pathway -> Cellular ODE Perturbation
    c_out = c_eng.run(
        EngineInput(
            task="simulate",
            payload={"ras_constitutive_boost": min(1.5, 0.2 + 1.0 * seq_score)},
            seed=seed,
        )
    )
    steady_erk = float(c_out.results["ode_perturbed_steady_state"]["ERK_active"])
    erk_delta = float(c_out.results["erk_activity_delta"])
    transitions.append(
        BiologicalTransition(
            transition_id="pathway_to_cell",
            from_scale="pathway",
            to_scale="cell",
            input_entity=f"PATHWAY:MAPK:{g_sym}",
            output_entity="CELL:ERK_ACTIVITY",
            status=TransitionContractStatus.SUPPORTED_WITH_ASSUMPTIONS,
            causal_tier=CausalEvidenceTier.MECHANISTIC_SIMULATION,
            model_or_source="cellular_engine.mapk_ode",
            numeric_effect=round(min(1.0, max(0.0, steady_erk)), 4),
            uncertainty_std=0.15,
            assumptions=["Qualitative MAPK Hill-kinetic ODE; assumes mutation scales effective RAS signaling activity."],
            evidence_summary=f"Simulated MAPK/ERK steady state={steady_erk:.4f} (delta={erk_delta:+.4f} vs WT).",
            details={"steady_state": c_out.results["ode_perturbed_steady_state"], "erk_activity_delta": erk_delta},
        )
    )

    # 7 & 8. Explicit Refusals (Cell -> Tissue & Tissue -> Organism)
    transitions.append(
        BiologicalTransition(
            transition_id="cell_to_tissue",
            from_scale="cell",
            to_scale="tissue",
            input_entity="CELL:ERK_ACTIVITY",
            output_entity=None,
            status=TransitionContractStatus.INSUFFICIENT_EVIDENCE,
            causal_tier=CausalEvidenceTier.CORRELATION,
            model_or_source="spatial_tissue_gate",
            failure_reason="No matched pathologist-annotated spatial cohort linking single-variant ERK shift to niche architecture.",
            evidence_summary="Chain stopped honestly: INSUFFICIENT_EVIDENCE (numeric_effect=None).",
        )
    )
    transitions.append(
        BiologicalTransition(
            transition_id="tissue_to_organism",
            from_scale="tissue",
            to_scale="organism",
            input_entity="TISSUE:NONE",
            output_entity=None,
            status=TransitionContractStatus.UNAVAILABLE,
            causal_tier=CausalEvidenceTier.CORRELATION,
            model_or_source="organism_gate",
            failure_reason="Validated whole-body oncology/physiological phenotype simulator unavailable.",
            evidence_summary="Chain stopped honestly: UNAVAILABLE (numeric_effect=None).",
        )
    )

    supported = [t for t in transitions if t.status in {TransitionContractStatus.SUPPORTED, TransitionContractStatus.SUPPORTED_WITH_ASSUMPTIONS}]
    stopped = next((t.transition_id for t in transitions if t.status not in {TransitionContractStatus.SUPPORTED, TransitionContractStatus.SUPPORTED_WITH_ASSUMPTIONS}), None)
    # Propagate MC uncertainty across supported numeric hops ONLY
    means = [float(t.numeric_effect) for t in supported if t.numeric_effect is not None]
    stds = [float(t.uncertainty_std or 0.1) for t in supported if t.numeric_effect is not None]
    rng = np.random.default_rng(seed)
    draws = np.ones(400, dtype=np.float64)
    for m, s in zip(means, stds):
        draws *= np.clip(rng.normal(m, max(s, 1e-4), size=400), 0.0, 1.0)
    return CrossScaleDAGReport(
        workflow_id="flagship_1_variant_to_cell_v310",
        query_entity=f"{g_sym}:{ann['hgvs_c']} ({hgvs_p})",
        transitions=transitions,
        stopped_at_transition=stopped,
        supported_hop_count=len(supported),
        propagated_uncertainty={
            "mean": round(float(draws.mean()), 4),
            "std": round(float(draws.std()), 4),
            "ci95": [round(float(np.percentile(draws, 2.5)), 4), round(float(np.percentile(draws, 97.5)), 4)],
            "n_samples": 400,
        },
        in_silico_only=True,
        experimentally_validated=False,
        clinical_use_permitted=False,
    )
