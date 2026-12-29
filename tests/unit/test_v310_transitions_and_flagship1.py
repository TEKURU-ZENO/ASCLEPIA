"""Tests for v3.10.0: BiologicalTransition refusal invariant, KG 3.0 assay stratification, and Flagship 1."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from core.schemas.transitions import (
    BiologicalTransition,
    CausalEvidenceTier,
    TransitionContractStatus,
)
from knowledge_graph.graph import BiologicalKnowledgeGraph
from knowledge_graph.schemas.kg_schema import EntityType, KGEdge, KGNode, RelationType
from pipelines.flagship_variant_to_cell import run_flagship_variant_to_cell


def test_transition_rejects_numeric_effect_when_insufficient_evidence() -> None:
    with pytest.raises(ValidationError, match="MUST NOT carry a numeric_effect"):
        BiologicalTransition(
            transition_id="cell_to_tissue",
            from_scale="cell",
            to_scale="tissue",
            input_entity="CELL:X",
            status=TransitionContractStatus.INSUFFICIENT_EVIDENCE,
            causal_tier=CausalEvidenceTier.CORRELATION,
            model_or_source="gate",
            numeric_effect=0.42,
        )


def test_kg_strictly_separates_physical_vs_functional_edges() -> None:
    kg = BiologicalKnowledgeGraph()
    kg.add_node(KGNode(node_id="PROTEIN:P1", entity_type=EntityType.PROTEIN, name="P1"))
    kg.add_node(KGNode(node_id="PROTEIN:P2", entity_type=EntityType.PROTEIN, name="P2"))
    kg.add_node(KGNode(node_id="PROTEIN:P3", entity_type=EntityType.PROTEIN, name="P3"))
    kg.add_edge(KGEdge(source_id="PROTEIN:P1", target_id="PROTEIN:P2", relation=RelationType.INTERACTS_WITH, confidence=0.85, source="BioPlex", source_db="BioPlex_293T", evidence_type="experimental"))
    kg.add_edge(KGEdge(source_id="PROTEIN:P1", target_id="PROTEIN:P3", relation=RelationType.INTERACTS_WITH, confidence=0.95, source="STRING", source_db="STRING", evidence_type="functional_association"))

    phys = kg.query_physical_interactions("PROTEIN:P1")
    func = kg.query_functional_associations("PROTEIN:P1")
    assert len(phys) == 1 and phys[0]["node_id"] == "PROTEIN:P2"
    assert len(func) == 1 and func[0]["node_id"] == "PROTEIN:P3"
    audit = kg.validate_evidence_records()
    assert audit["n_missing_required_fields"] == 0
    assert audit["n_experimental_edges"] == 1
    assert audit["n_functional_association_edges"] == 1


def test_flagship_1_kras_g12d_executes_and_stops_honestly() -> None:
    dag = run_flagship_variant_to_cell(gene="KRAS", cds_pos=35, ref="G", alt="A", use_llr=False)
    assert dag.in_silico_only is True
    assert dag.experimentally_validated is False
    assert dag.clinical_use_permitted is False
    assert dag.supported_hop_count >= 5
    by_id = {t.transition_id: t for t in dag.transitions}
    assert by_id["genome_to_transcript"].status == TransitionContractStatus.SUPPORTED
    assert by_id["cell_to_tissue"].status == TransitionContractStatus.INSUFFICIENT_EVIDENCE
    assert by_id["cell_to_tissue"].numeric_effect is None
    assert by_id["tissue_to_organism"].status == TransitionContractStatus.UNAVAILABLE
    assert by_id["tissue_to_organism"].numeric_effect is None
