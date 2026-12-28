"""Adversarial leakage & scientific integrity tests for Wave 2–4 upgrades."""

from __future__ import annotations

import torch

from core.schemas.contracts import EngineInput
from engines.genome_engine.engine import GenomeEvolutionEngine
from engines.genome_engine.variants import apply_cds_mutation
from engines.protein_engine.embeddings import analyze_pdb_text
from engines.protein_engine.ppi import cluster_disjoint_edge_split, cluster_sequences_by_kmer_identity
from engines.tissue_engine.spatial import compute_morans_i_permutation, spatial_block_split
from knowledge_graph.graph import BiologicalKnowledgeGraph
from knowledge_graph.schemas.kg_schema import EntityType, KGEdge, KGNode, RelationType


def test_cluster_disjoint_ppi_zero_homology_leakage() -> None:
    # Two near-identical sequence pairs + 4 distinct sequences -> pairs must stay in same cluster
    s_a = "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHHYREQ"
    s_b = "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHHYREK"
    seqs = [
        s_a, s_b,
        "ACDEFGHIKLMNPQRSTVWY" * 4, "ACDEFGHIKLMNPQRSTVWA" * 4,
        "MKKLLLVVVIIIAAAGGSS" * 4,
        "RRDDDEEEQQQNNNHHHKK" * 4,
        "WWFFYYYPPPCCCMMMTTT" * 4,
        "GGGGSSSSAAAATTTTQQQ" * 4,
    ]
    cids = cluster_sequences_by_kmer_identity(seqs, k=3, jaccard_threshold=0.25)
    assert cids[0] == cids[1], "Near-identical proteins must share a homology cluster"
    assert cids[2] == cids[3], "Near-identical proteins must share a homology cluster"
    assert len(set(cids)) >= 4

    # Build connected ring-like graph over 8 nodes
    u, v = [], []
    for i in range(8):
        for j in (i + 1, i + 2):
            jj = j % 8
            u.extend([i, jj])
            v.extend([jj, i])
    ei = torch.tensor([u, v], dtype=torch.long)
    sp = cluster_disjoint_edge_split(8, ei, cids, test_node_frac=0.25, seed=42, negative_strategy="degree_matched")
    tr_c = {cids[i] for i in sp["train_nodes"]}
    te_c = {cids[i] for i in sp["test_nodes"]}
    assert not (tr_c & te_c), "Homology cluster leaked across train/test!"
    te_set = set(sp["test_nodes"])
    for a, b in sp["train_pos"]:
        assert a not in te_set and b not in te_set
    for a, b in sp["test_neg"]:
        assert a in te_set or b in te_set


def test_genome_no_silent_default_conservation() -> None:
    eng = GenomeEvolutionEngine()
    out = eng.run(EngineInput(task="annotate_variant", payload={"gene": "KRAS", "cds_pos": 35, "ref": "G", "alt": "A"}))
    assert out.results["conservation_source"] == "not_provided"
    assert any("no default conservation prior" in w.lower() for w in out.warnings)


def test_genome_mnv_and_complex_indel() -> None:
    cds = "ATGGCTGAGGTTGGTGGTCGT"
    mnv = apply_cds_mutation(cds, 4, "GC", "AA")
    assert mnv["consequence"].startswith("mnv_")
    cindel = apply_cds_mutation(cds, 4, "GCT", "AAAA")
    assert cindel["consequence"] == "complex_frameshift_indel"


def test_pdb_quality_flags() -> None:
    mini_pdb = (
        "REMARK   2 RESOLUTION.    3.40 ANGSTROM.\n"
        "ATOM      1  CA  MET A   1       0.000   0.000   0.000  1.00 75.00           C\n"
        "ATOM      2  CA  THR A   5       3.800   0.000   0.000  1.00 72.00           C\n"
        "END\n"
    )
    q = analyze_pdb_text(mini_pdb, source_provenance="unit_test")
    assert q["resolution_angstrom"] == 3.4
    assert q["missing_residue_gaps"] == 1
    assert "low_resolution_gt_3A" in q["quality_flags"]
    assert "high_flexibility_bfactor_gt_60" in q["quality_flags"]
    assert q["source_provenance"] == "unit_test"


def test_spatial_block_holdout_and_morans_perm() -> None:
    import numpy as np

    xs, ys = np.meshgrid(np.arange(10, dtype=float), np.arange(10, dtype=float))
    coords = np.column_stack([xs.ravel(), ys.ravel()])
    tr, te, info = spatial_block_split(coords, n_blocks_x=2, n_blocks_y=2, test_block_idx=0, buffer_radius=1.1)
    assert not np.any(tr & te)
    assert info["n_buffered_excluded"] > 0
    vals = coords[:, 0]  # strong spatial gradient
    edges = [(i, i + 1) for i in range(99) if (i + 1) % 10 != 0]
    mp = compute_morans_i_permutation(vals, edges, n_permutations=49, seed=42)
    assert mp["morans_i"] > 0.7 and mp["p_value"] <= 0.05


def test_kg_contradiction_detection() -> None:
    kg = BiologicalKnowledgeGraph()
    kg.add_node(KGNode(node_id="GENE:X", entity_type=EntityType.GENE, name="X"))
    kg.add_node(KGNode(node_id="DISEASE:Y", entity_type=EntityType.DISEASE, name="Y"))
    kg.add_edge(KGEdge(source_id="GENE:X", target_id="DISEASE:Y", relation=RelationType.ASSOCIATED_WITH, confidence=0.95, source="experimental_study", evidence_type="experimental"))
    kg.add_edge(KGEdge(source_id="GENE:X", target_id="DISEASE:Y", relation=RelationType.ASSOCIATED_WITH, confidence=0.10, source="in_silico_probe", evidence_type="computational_prediction", is_synthetic=True))
    res = kg.detect_contradictions()
    assert len(res) == 1
    assert res[0]["relation"] == "ASSOCIATED_WITH"
