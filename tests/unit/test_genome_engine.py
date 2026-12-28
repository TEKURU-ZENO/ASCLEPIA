"""Unit & scientific validation tests for Phase 2 Genome & Evolution Engine."""

from __future__ import annotations

import numpy as np
import pytest

from core.exceptions.errors import DataValidationError
from core.schemas.contracts import EngineInput, GenomicVariant
from engines.genome_engine import GenomeEvolutionEngine
from engines.genome_engine.evolution import kimura_2p_distance, pairwise_k2p_matrix, shannon_conservation, upgma_newick
from engines.genome_engine.variants import apply_cds_mutation, grantham_distance, normalize_variant, parse_vcf_text
from models.genome.variant_classifier import VariantImpactClassifier, featurize_variant_effect


def test_variant_normalization_and_vcf():
    v = normalize_variant(GenomicVariant(chrom="12", pos=100, ref="ATG", alt="ACG"))
    assert v.chrom == "chr12"
    assert v.pos == 101
    assert v.ref == "T"
    assert v.alt == "C"

    vcf = """\
##fileformat=VCFv4.2
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO
12\t25245350\trs121913529\tC\tT\t.\tPASS\tGENE=KRAS
17\t7675088\t.\tC\tT,A\t.\tPASS\tGENE=TP53
"""
    parsed = parse_vcf_text(vcf)
    assert len(parsed) == 3
    assert parsed[0].canonical_id == "rs121913529"
    assert parsed[1].gene == "TP53"


def test_kras_g12d_and_tp53_r175h_and_braf_v600e_annotations():
    eng = GenomeEvolutionEngine()
    kras = eng.run(EngineInput(task="annotate_variant", payload={"gene": "KRAS", "cds_pos": 35, "ref": "G", "alt": "A"}))
    ann = kras.results["variant_annotation"]
    assert ann["hgvs_p"] == "p.G12D"
    assert ann["consequence"] == "missense_variant"
    assert ann["ref_codon"] == "GGT"
    assert ann["alt_codon"] == "GAT"
    assert kras.results["impact_prediction"]["label_scope"] == "functional_impact_not_clinical_classification"

    tp53_pos = 524 if len(eng.run(EngineInput(task="annotate_variant", payload={"gene": "TP53"})).results["wt_protein_seq"]) > 100 else 26
    tp53 = eng.run(EngineInput(task="annotate_variant", payload={"gene": "TP53", "cds_pos": tp53_pos, "ref": "G", "alt": "A"}))
    assert tp53.results["variant_annotation"]["ref_aa"] == "R"
    assert tp53.results["variant_annotation"]["alt_aa"] == "H"

    braf_pos = 1799 if len(eng.run(EngineInput(task="annotate_variant", payload={"gene": "BRAF"})).results["wt_protein_seq"]) > 100 else 14
    braf = eng.run(EngineInput(task="annotate_variant", payload={"gene": "BRAF", "cds_pos": braf_pos, "ref": "T", "alt": "A"}))
    assert braf.results["variant_annotation"]["ref_aa"] == "V"
    assert braf.results["variant_annotation"]["alt_aa"] == "E"


def test_frameshift_synonymous_and_stop_gained():
    cds = "ATGGCTAAATAG"  # M-A-K-*
    syn = apply_cds_mutation(cds, 6, "T", "C")
    assert syn["consequence"] == "synonymous_variant"
    assert grantham_distance("A", "A") == 0.0

    fs = apply_cds_mutation(cds, 4, "G", "GA")
    assert fs["consequence"] == "frameshift_variant"

    stop = apply_cds_mutation(cds, 7, "A", "T")
    assert stop["consequence"] == "stop_gained"

    with pytest.raises(DataValidationError):
        apply_cds_mutation(cds, 1, "C", "G")  # REF mismatch


def test_conservation_and_phylogeny():
    aln = ["ACGTACGT", "ACGTACGT", "ACGTACGA", "ACGTTTGT"]
    cons = shannon_conservation(aln)
    assert cons["conservation_scores"][0] == 1.0
    assert cons["conservation_scores"][4] < 1.0

    assert kimura_2p_distance("ACGTACGT", "ACGTACGT") == 0.0
    assert kimura_2p_distance("ACGTACGT", "GCGTACGT") > 0.0
    mat = pairwise_k2p_matrix(["s1", "s2", "s3", "s4"], aln)
    tree = upgma_newick(mat["names"], mat["matrix"])
    assert tree.endswith(";") and "s1" in tree and "s4" in tree


def test_variant_classifier_group_split():
    rng = np.random.default_rng(7)
    X_list, y_list, g_list = [], [], []
    for i in range(60):
        is_sev = i % 2 == 0
        ann = {
            "consequence": "missense_variant" if is_sev else "synonymous_variant",
            "grantham_distance": float(rng.uniform(90, 180) if is_sev else 0.0),
            "codon_position": int(rng.integers(1, 90)),
            "wt_cds_length": 300,
        }
        X_list.append(featurize_variant_effect(ann, float(rng.uniform(0.6, 1.0) if is_sev else rng.uniform(0.1, 0.5))))
        y_list.append(1 if is_sev else 0)
        g_list.append(f"G{i % 6}")
    clf = VariantImpactClassifier(seed=42)
    report = clf.fit_evaluate(np.vstack(X_list), np.array(y_list), groups=np.array(g_list))
    assert report["roc_auc"] >= 0.85
    assert "baseline_grantham_roc_auc" in report
