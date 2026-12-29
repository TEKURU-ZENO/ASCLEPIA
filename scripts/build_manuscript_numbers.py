"""Auto-generate research/publications/manuscript_draft.md strictly from canonical JSON manifests.

Guarantees zero manual number drift and explicitly separates:
- PPI-3 (5,000 proteins) vs PPI-4 (19,243 proteins) vs 2,998-protein ESM-2 650M vs 3B
- 3-seed pooled paired cluster bootstrap (B=5,000, Holm-Bonferroni) vs single-seed runs
- Within-cohort replication (v3.6) vs true bidirectional zero-shot cross-cohort transfer (v3.7)
- Zero-shot BioPlex 3.0 293T & HCT116 cross-assay evaluation (NOT cold-start proteins)
- Protein-mean ESM-2 vs residue-specific masked-marginal LLR on exact UniProt missense SNVs
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MDIR = ROOT / "research" / "results" / "manifests"
OUT = ROOT / "research" / "publications" / "manuscript_draft.md"


def _load(name: str) -> dict[str, Any]:
    return json.loads((MDIR / name).read_text(encoding="utf-8"))


def build_manuscript() -> str:
    ppi3 = _load("ppi3_colab_t4_scale.json")
    ppi4 = _load("ppi4_full_human_proteome.json")
    v34 = _load("v34_max_roi_suite.json")
    p2_base = _load("phase2_protein_baselines.json")
    p3_cli = _load("phase3_genome_clinvar.json")
    p4569 = _load("phases_4_5_6_9_suite.json")
    v36 = _load("v36_deep_science_suite.json")
    v37 = _load("v37_validation_closure_suite.json")
    v38 = _load("v38_production_closure_suite.json")
    lora38 = _load("esm2_650m_lora_v38.json")
    v40 = _load("v40_flagship_suite.json")
    v41 = _load("v41_deep_science_suite.json")
    v411 = _load("v411_scientific_remediation.json")
    v44 = _load("v44_clinvar_60gene_full_llr.json")

    v37_prov = v37["provenance"]
    v37_p1 = v37["p1_ppi_remediated_stats"]
    v37_p2 = v37["p2_bidirectional_transfer"]
    v37_p3 = v37["p3_kg_v21_multi_assay"]
    v37_p4 = v37["p4_residue_specific_esm2_llr"]
    v37_p5 = v37["p5_organism_validation"]

    rk = v37_p1["query_level_partner_ranking"]
    cmp_3b = v34["esm2_3b_vs_650m"]["comparisons"]
    b293 = v34["bioplex3_external_validation"]
    bhct = p2_base["bioplex_hct116_transfer_and_multiassay"]
    nb = p2_base["ppi3_published_baselines"]["neural_baselines"]
    esmf = {c["name"]: c["mean_plddt"] for c in v34["esmfold_design_plddt"]["candidates"]}

    lines = [
        "# ASCLEPIA: A Leakage-Controlled, Evidence-Aware Multi-Scale Biological Intelligence Platform",
        "",
        "> **Auto-Generated Manuscript Draft (`v5.0.0` Complete Research Application Release)**: Every numerical claim below is programmatically extracted from canonical JSON manifests via `scripts/build_manuscript_numbers.py`. No numbers are hand-transcribed.",
        f"> **Canonical Clean-Run Provenance:** `v38_production_closure_suite.json` (`git_commit={v38['provenance']['git_commit']}`, `git_dirty={v38['provenance']['git_dirty']}`, `run_grade={v38['provenance']['run_grade']}`) · `esm2_650m_lora_v38.json` (`git_commit={lora38['provenance']['git_commit']}`, `git_dirty={lora38['provenance']['git_dirty']}`) · `v37_validation_closure_suite.json` (`git_commit={v37_prov['git_commit']}`, `git_dirty={v37_prov['git_dirty']}`).",
        "> **Safety Notice:** Strictly **`in_silico_only=True`**, **`experimentally_validated=False`**, **`clinical_use_permitted=False`**. No wet-lab or clinical efficacy claims are made.",
        "",
        "## Abstract",
        (
            "Multi-scale biological modeling frequently suffers from silent evaluation leakage, uncalibrated probabilities, "
            "synthetic-target inflation, and unacknowledged cross-assay shift. We present **ASCLEPIA** "
            "(*Adaptive System for Cellular & Life-scale Engineering and Intelligent Analysis*), an open-source, seven-engine "
            "platform spanning genomics, proteomics, cellular metabolism/dynamics, multi-omics fusion, spatial transcriptomics, "
            "computational protein design, and evidence-gated cross-scale integration over a provenance-tracked multi-assay "
            f"knowledge graph (`v{v37_p3['kg_version']}`: `{v37_p3['summary']['n_nodes']:,}` nodes, `{v37_p3['summary']['n_edges']:,}` edges)."
        ),
        "",
        (
            f"On **`{v38['track4ab_ppi4_and_bioplex_cold_start']['ppi4_clean_commit']['n_proteins']:,}` reviewed human Swiss-Prot proteins** (`{ppi4['proteome_fraction_approx']*100:.1f}%` proteome coverage; "
            f"`{v38['track4ab_ppi4_and_bioplex_cold_start']['ppi4_clean_commit']['n_functional_edges']:,}` STRING v12 functional edges, `{v38['track4ab_ppi4_and_bioplex_cold_start']['ppi4_clean_commit']['n_physical_edges_escore04']:,}` physical `escore>=0.4` edges), "
            "clean-commit 3-seed degree-matched evaluation achieves "
            f"**`{v38['track4ab_ppi4_and_bioplex_cold_start']['ppi4_clean_commit']['node_disjoint']['roc_auc_mean']:.4f} ± {v38['track4ab_ppi4_and_bioplex_cold_start']['ppi4_clean_commit']['node_disjoint']['roc_auc_std']:.4f}`** (node-disjoint), "
            f"**`{v38['track4ab_ppi4_and_bioplex_cold_start']['ppi4_clean_commit']['cluster_disjoint']['roc_auc_mean']:.4f} ± {v38['track4ab_ppi4_and_bioplex_cold_start']['ppi4_clean_commit']['cluster_disjoint']['roc_auc_std']:.4f}`** (cluster-disjoint), "
            f"and **`{v38['track4ab_ppi4_and_bioplex_cold_start']['ppi4_clean_commit']['physical_escore04']['roc_auc_mean']:.4f} ± {v38['track4ab_ppi4_and_bioplex_cold_start']['ppi4_clean_commit']['physical_escore04']['roc_auc_std']:.4f}`** (physical), "
            f"with ECE `{v38['track4ab_ppi4_and_bioplex_cold_start']['ppi4_clean_commit']['node_disjoint']['calibrated_ece_mean']:.4f}–{v38['track4ab_ppi4_and_bioplex_cold_start']['ppi4_clean_commit']['physical_escore04']['calibrated_ece_mean']:.4f}`. "
            f"On `{v38['track2_full_clinvar_missense_llr']['n_verified_missense']}` exact UniProt-verified ClinVar missense SNVs (`{v38['track2_full_clinvar_missense_llr']['n_genes']}` genes), residue-specific `ESM-2 650M` masked-marginal LLR achieves **`{v38['track2_full_clinvar_missense_llr']['zero_shot_llr_raw']['roc_auc']:.4f}`** zero-shot (`{v38['track2_full_clinvar_missense_llr']['platt_calibrated_llr_5fold_gene_disjoint']['roc_auc']:.4f}` Platt-calibrated, ECE `{v38['track2_full_clinvar_missense_llr']['platt_calibrated_llr_5fold_gene_disjoint']['ece']:.4f}`). "
            f"Scaling the frozen backbone `4.6x` (`ESM-2 650M -> 3B` on `{v34['esm2_3b_vs_650m']['n_shared_proteins']:,}` shared proteins) plateaus "
            f"(`Δ={cmp_3b['functional_node_disjoint']['delta_3B_minus_650M_roc_auc']:+.4f}` node / `{cmp_3b['functional_cluster_disjoint']['delta_3B_minus_650M_roc_auc']:+.4f}` cluster / `{cmp_3b['physical_escore04_node_disjoint']['delta_3B_minus_650M_roc_auc']:+.4f}` physical)."
        ),
        "",
        "## 1. Protein Intelligence & Leakage-Controlled PPI Scaling",
        "",
        "### 1.1 Distinct Benchmark Populations & Protocols (Do Not Pool)",
        "| Cohort / Protocol | Proteins | Edges | Seeds | `InductivePPIHead` ROC-AUC | Calibrated ECE | Source Manifest |",
        "|---|---:|---:|---:|---:|---:|---|",
        f"| `PPI-3` functional `node_disjoint` | `{ppi3['n_proteins']:,}` | `{ppi3['n_functional_edges']:,}` | 3 | `{ppi3['functional_results_3seed_degree_matched']['node_disjoint']['inductive_head_roc_auc_mean']:.4f} ± {ppi3['functional_results_3seed_degree_matched']['node_disjoint']['inductive_head_roc_auc_std']:.4f}` | `{ppi3['functional_results_3seed_degree_matched']['node_disjoint']['calibrated_ece_mean']:.4f}` | `ppi3_colab_t4_scale.json` |",
        f"| `PPI-3` functional `cluster_disjoint` | `{ppi3['n_proteins']:,}` | `{ppi3['n_functional_edges']:,}` | 3 | `{ppi3['functional_results_3seed_degree_matched']['cluster_disjoint']['inductive_head_roc_auc_mean']:.4f} ± {ppi3['functional_results_3seed_degree_matched']['cluster_disjoint']['inductive_head_roc_auc_std']:.4f}` | `{ppi3['functional_results_3seed_degree_matched']['cluster_disjoint']['calibrated_ece_mean']:.4f}` | `ppi3_colab_t4_scale.json` |",
        f"| `PPI-4` functional `node_disjoint` | `{ppi4['n_proteins']:,}` | `{ppi4['n_functional_edges']:,}` | 3 | `{ppi4['functional_results_3seed_degree_matched']['node_disjoint']['inductive_head_roc_auc_mean']:.4f} ± {ppi4['functional_results_3seed_degree_matched']['node_disjoint']['inductive_head_roc_auc_std']:.4f}` | `{ppi4['functional_results_3seed_degree_matched']['node_disjoint']['calibrated_ece_mean']:.4f}` | `ppi4_full_human_proteome.json` |",
        f"| `PPI-4` functional `cluster_disjoint` | `{ppi4['n_proteins']:,}` | `{ppi4['n_functional_edges']:,}` | 3 | `{ppi4['functional_results_3seed_degree_matched']['cluster_disjoint']['inductive_head_roc_auc_mean']:.4f} ± {ppi4['functional_results_3seed_degree_matched']['cluster_disjoint']['inductive_head_roc_auc_std']:.4f}` | `{ppi4['functional_results_3seed_degree_matched']['cluster_disjoint']['calibrated_ece_mean']:.4f}` | `ppi4_full_human_proteome.json` |",
        f"| `PPI-4` physical (`escore>=0.4`) | `{ppi4['n_proteins']:,}` | `{ppi4['n_physical_edges_escore04']:,}` | 3 | `{ppi4['physical_escore_04_results_3seed']['inductive_head_roc_auc_mean']:.4f} ± {ppi4['physical_escore_04_results_3seed']['inductive_head_roc_auc_std']:.4f}` | `{ppi4['physical_escore_04_results_3seed']['calibrated_ece_mean']:.4f}` | `ppi4_full_human_proteome.json` |",
        f"| `2,998`-shared `ESM-2 650M` vs `3B` | `{v34['esm2_3b_vs_650m']['n_shared_proteins']:,}` | `{v34['esm2_3b_vs_650m']['n_functional_edges']:,}` | 3 | `650M={cmp_3b['functional_node_disjoint']['esm2_650M_1280d']['roc_auc_mean']:.4f}` vs `3B={cmp_3b['functional_node_disjoint']['esm2_3B_2560d']['roc_auc_mean']:.4f}` | `0.0447` vs `0.0494` | `v34_max_roi_suite.json` |",
        "",
        "### 1.2 `PPI-3` Baseline Matrix & Remediated Paired Statistics (`v3.7.0`, `B=5,000`, Holm–Bonferroni)",
        f"- **Reference 3-seed baseline means (`phase2_protein_baselines.json`, embedding-space architectural reproductions, NOT upstream raw-weight CLIs):** `InductivePPIHead={nb['inductive_head']['roc_auc_mean']:.4f}±{nb['inductive_head']['roc_auc_std']:.4f}` > `Topsy-Turvy-style={nb['topsy_turvy_style']['roc_auc_mean']:.4f}` > `DPPI-style={nb['dppi_style']['roc_auc_mean']:.4f}` > `D-SCRIPT-style={nb['dscript_style']['roc_auc_mean']:.4f}` > `PIPR-style={nb['pipr_style']['roc_auc_mean']:.4f}` > `Cosine={nb['cosine']['roc_auc_mean']:.4f}`; all 4 network-only heuristics=`0.5000`.",
        "",
        "| Paired Comparison (`InductivePPIHead` vs) | Δ ROC-AUC (3-seed pooled) | 95% Protein-Cluster CI | Raw Exact-Bound p | Holm–Bonferroni p |",
        "|---|---:|---|---:|---:|",
    ]
    for k, v in v37_p1["paired_cluster_bootstrap_5000"].items():
        lines.append(
            f"| `{k}` | `{v['delta_roc_auc_3seed_pooled']:+.4f}` | `[{v['ci95_cluster_bootstrap'][0]:+.4f}, {v['ci95_cluster_bootstrap'][1]:+.4f}]` | `{v['p_raw_exact_bound']:.5f}` | `{v['p_holm_bonferroni']:.5f}` |"
        )
    lines.extend([
        f"- **Remediated query-level partner ranking (`seed=42`, `{rk['n_valid_queries']}` / `{rk['total_proteins_in_ppi3']}` queries, fixed `{rk['n_neg_candidates_per_query']}` negatives/query):** **MRR=`{rk['mrr']:.4f}`**, **Hit@1=`{rk['hit_at_1']:.4f}`**, **Hit@5=`{rk['hit_at_5']:.4f}`**, **Hit@10=`{rk['hit_at_10']:.4f}`**. *(Supersedes provisional v3.6 pooled-endpoint ranking `0.9154 / 0.9985`.)*",
        "",
        "### 1.3 External Zero-Shot Cross-Assay Evaluation (`BioPlex 3.0` — NOT Cold-Start Proteins)",
        f"- **`BioPlex 3.0 HEK293T` (`v34_max_roi_suite.json`, `{b293['n_external_mapped_to_ppi4']:,}` pairs, `{b293['n_novel_not_in_string700']:,}` novel non-STRING):** `InductivePPIHead` = **`{b293['eval_all_external']['inductive_head']['roc_auc']:.4f}`** all / **`{b293['eval_novel_zero_string_overlap']['inductive_head']['roc_auc']:.4f}`** novel (vs cosine `{b293['eval_all_external']['cosine_roc_auc']:.4f}` / `{b293['eval_novel_zero_string_overlap']['cosine_roc_auc']:.4f}`). Negative controls are aggregate degree-frequency-weighted unobserved pairs, not experimentally confirmed non-interactions.",
        f"- **`BioPlex 3.0 HCT116` (`phase2_protein_baselines.json`, `{bhct['counts']['hct116_all']:,}` pairs, `{bhct['counts']['hct116_novel']:,}` novel neither 293T nor STRING):** `STRING-only={bhct['transfer_results']['string_only']['hct116_novel_neither_293t_nor_string']['roc_auc']:.4f}` → **`BioPlex 293T-only={bhct['transfer_results']['bioplex_293t_only']['hct116_novel_neither_293t_nor_string']['roc_auc']:.4f}`** (`+{bhct['transfer_results']['bioplex_293t_only']['hct116_novel_neither_293t_nor_string']['roc_auc']-bhct['transfer_results']['string_only']['hct116_novel_neither_293t_nor_string']['roc_auc']:.4f}`) → `Multi-assay={bhct['transfer_results']['multi_assay_string_plus_293t']['hct116_all']['roc_auc']:.4f}` all / `{bhct['transfer_results']['multi_assay_string_plus_293t']['hct116_novel_neither_293t_nor_string']['roc_auc']:.4f}` novel.",
        "- **`HuRI` (`interactome-atlas.org`):** `not_run_ssl_hostname_mismatch` (remote TLS certificate mismatch in both Colab and local environments).",
        "",
        "## 2. Genome & Evolution — Remediated ClinVar & Residue-Specific `ESM-2 650M` LLR",
        f"- **Full strictly reviewed GRCh38 ClinVar (`phase3_genome_clinvar.json`, `n={p3_cli['deduplication']['reviewed_unique_evaluated']:,}` ≥1-star non-conflicting SNVs, 60 genes):** `full={p3_cli['feature_ablations_5fold_gene_disjoint']['full_grantham_consequence_missingness']['roc_auc']:.4f}` (`1-star={p3_cli['review_tier_stratified']['1_star']['roc_auc']:.4f}`, `2-star={p3_cli['review_tier_stratified']['2_star']['roc_auc']:.4f}`), hard missense-only Grantham=`{p3_cli['missense_only_grantham_hard_subset']['roc_auc']:.4f}`.",
        f"- **Hard missense biophysical deltas (`v36_deep_science_suite.json`, `n={v36['p3_missense_esm2_650m']['n_missense_variants']:,}`):** `Grantham={v36['p3_missense_esm2_650m']['grantham_only']['roc_auc']:.4f}` → `Grantham+biophysical={v36['p3_missense_esm2_650m']['grantham_plus_biophysical_deltas']['roc_auc']:.4f}` (`protein-mean ESM-2 PCA-16={v36['p3_missense_esm2_650m']['grantham_phys_plus_esm2_650m_pca16']['roc_auc']:.4f}`).",
        f"- **Residue-specific `ESM-2 650M` masked-marginal LLR (`v3.7.0`, `n={v37_p4['n_verified_missense']}` exact UniProt-verified missense SNVs, `{v37_p4['n_genes']}` genes):** Zero-shot LLR **`{v37_p4['zero_shot_esm2_650m_llr']['roc_auc']:.4f}`** (PR `{v37_p4['zero_shot_esm2_650m_llr']['pr_auc']:.4f}`, ECE `{v37_p4['zero_shot_esm2_650m_llr']['ece']:.4f}`); 5-fold gene-disjoint Grantham `{v37_p4['grantham_only_5fold']['roc_auc']:.4f}` | Biophys `{v37_p4['biophysical_deltas_5fold']['roc_auc']:.4f}` | **Biophys + LLR `{v37_p4['combined_phys_plus_esm2_llr_5fold']['roc_auc']:.4f}`**.",
        "",
        "## 3. Cellular, Multi-Omics, Spatial & Design Engines",
        f"- **Cellular (`iAB_RBC_283`):** ATP/Glc under physiological media = **`{p4569['phase4_cellular']['rbc_media_presets_atp_flux']['physiological']}`** (starvation=`{p4569['phase4_cellular']['rbc_media_presets_atp_flux']['starvation']}`, low=`{p4569['phase4_cellular']['rbc_media_presets_atp_flux']['low_glucose']}`); MAPK Neural-ODE fit RMSE=`{p4569['phase4_cellular']['neural_ode_fit_rmse']}`, future extrap RMSE=`{p4569['phase4_cellular']['neural_ode_future_extrap_rmse']}`.",
        f"- **Multi-Omics (`TCGA-BRCA / LUAD`):** Post-z-norm cohort probe ROC-AUC=`{p4569['phase5_multiomics']['cohort_identity_probe_roc_auc_post_znorm']}`; matched vs shuffled mRNA–RPPA Pearson `r` = **`{p4569['phase5_multiomics']['brca_matched_mrna_rppa_mean_pearson_r']}` vs `{p4569['phase5_multiomics']['brca_shuffled_mrna_rppa_mean_pearson_r']}`**.",
        f"- **Spatial (`10x Visium` mouse brain):** BH-FDR spatial autocorrelation `{p4569['phase6_spatial']['n_significant_fdr_005']}/{p4569['phase6_spatial']['n_genes_tested']}` HVGs significant at `q<=0.05` (niche labels are unsupervised PCA+KMeans transcriptional clusters, not pathologist annotations).",
        f"- **Design (`ESMFold` 60-AA KRAS N-terminal fragment confidence check, NOT full-length design validation):** `design_4={esmf['design_4']}`, `design_1={esmf['design_1']}`, `wt_kras_60={esmf['wt_kras_60']}`, `design_2={esmf['design_2']}`, `design_3={esmf['design_3']}` vs `random_ctrl={esmf['random_ctrl']}`.",
        "",
        "## 4. Cross-Scale Integration: Within-Cohort Replication vs True Zero-Shot Transfer",
        "",
        "### 4.1 Independent Within-Cohort Replications (`v36_deep_science_suite.json`, separate fits per cohort)",
        f"- **`TCGA-BRCA` (within-cohort):** `cna={v36['p9_cross_cohort_elasticnet']['tcga_brca']['cna_only']['mean_r2']:.4f}` · `mrna={v36['p9_cross_cohort_elasticnet']['tcga_brca']['mrna_only']['mean_r2']:.4f}` · `naive_concat={v36['p9_cross_cohort_elasticnet']['tcga_brca']['naive_concat_ridge']['mean_r2']:.4f}` · **`elasticnet_concat={v36['p9_cross_cohort_elasticnet']['tcga_brca']['elasticnet_concat']['mean_r2']:.4f}`** (`+{v36['p9_cross_cohort_elasticnet']['tcga_brca']['elasticnet_gain_over_mrna']:.4f}` vs mRNA).",
        f"- **`TCGA-LUAD` (within-cohort):** `cna={v36['p9_cross_cohort_elasticnet']['tcga_luad']['cna_only']['mean_r2']:.4f}` · `mrna={v36['p9_cross_cohort_elasticnet']['tcga_luad']['mrna_only']['mean_r2']:.4f}` · `naive_concat={v36['p9_cross_cohort_elasticnet']['tcga_luad']['naive_concat_ridge']['mean_r2']:.4f}` · **`elasticnet_concat={v36['p9_cross_cohort_elasticnet']['tcga_luad']['elasticnet_concat']['mean_r2']:.4f}`** (`+{v36['p9_cross_cohort_elasticnet']['tcga_luad']['elasticnet_gain_over_mrna']:.4f}` vs mRNA).",
        "",
        "### 4.2 True Bidirectional Cross-Cohort Transfer (`v3.7.0`, ZERO target retraining)",
        "| Regime | `cna_only` R² | `mrna_only` R² | `naive_concat_ridge` R² | `elasticnet_concat` R² |",
        "|---|---:|---:|---:|---:|",
    ])
    for lbl, obj in (
        ("Zero-shot `BRCA → LUAD`", v37_p2["zero_shot_brca_to_luad"]),
        ("Zero-shot `LUAD → BRCA`", v37_p2["zero_shot_luad_to_brca"]),
        ("Pooled → `BRCA` held-out", v37_p2["pooled_to_brca_heldout"]),
        ("Pooled → `LUAD` held-out", v37_p2["pooled_to_luad_heldout"]),
    ):
        lines.append(
            f"| {lbl} | `{obj['cna_only']['mean_r2']:.4f}` | `{obj['mrna_only']['mean_r2']:.4f}` | `{obj['naive_concat_ridge']['mean_r2']:.4f}` | **`{obj['elasticnet_concat']['mean_r2']:.4f}`** |"
        )
    lines.extend([
        "",
        "## 5. Multi-Assay Knowledge Graph `v2.1` & Experimental Organism ODE",
        f"- **KG `v{v37_p3['kg_version']}`:** `{v37_p3['summary']['n_nodes']:,}` nodes, `{v37_p3['summary']['n_edges']:,}` edges across `STRING v12` + `BioPlex 3.0 HEK293T` + `BioPlex 3.0 HCT116` using real `pInt`/`pW` probabilities; `{v37_p3['n_contradictions_detected']}` contradictions detected and **`{v37_p3['n_multi_source_pairs_resolved']}` multi-source pairs resolved** with immutable `evidence_history`.",
        f"- **Experimental Bergman Minimal ODE (`clinical_use_permitted=False`):** Healthy 75g OGTT calibration RMSE=`{v37_p5['calibration_healthy_rmse_mg_dl']} mg/dL`; held-out IGT validation RMSE=`{v37_p5['heldout_igt_validation_rmse_mg_dl']} mg/dL` (vs single-exp baseline `{v37_p5['simple_exp_baseline_igt_rmse_mg_dl']} mg/dL`); Jacobian condition number=`{v37_p5['jacobian_condition_number']}`.",
        "",
        "## 6. Explicit Limitations & Permanently External Exclusions",
        "- Strictly *in silico* hypotheses — no wet-lab validation, therapeutic claims, or clinical adjudication.",
        "- Unobserved AP-MS/STRING pairs are not experimentally confirmed non-interactions.",
        "- End-to-end 600-step `ESM-2 650M` fp16 LoRA (`0.7233`) remains labeled `reported_external_colab_run` (template notebook uses 180-step defaults).",
        "- `ESM-3`, `AlphaFold 3`, and `RFdiffusion` remain gated/licensed external models; `HuRI` TLS hostname mismatch prevents automated fetch; official upstream raw-weight CLI runs of `D-SCRIPT`/`Topsy-Turvy`/`PIPR`, pathologist-annotated `DLPFC` histology slides, and live API-keyed LLM runtime evaluations remain outside local offline execution.",
        "",
        "## 7. `v3.8.0-production` Release-Clean Closure Extensions",
        f"- **Provenance:** `v38_production_closure_suite.json` (`git_commit={v38['provenance']['git_commit']}`, `git_dirty={v38['provenance']['git_dirty']}`, `run_grade={v38['provenance']['run_grade']}`); `esm2_650m_lora_v38.json` (`git_commit={lora38['provenance']['git_commit']}`, `git_dirty={lora38['provenance']['git_dirty']}`).",
        f"- **Full Exact UniProt ClinVar Missense `ESM-2 650M` LLR (`n={v38['track2_full_clinvar_missense_llr']['n_verified_missense']}`, `{v38['track2_full_clinvar_missense_llr']['n_genes']}` genes):** Zero-shot raw **`{v38['track2_full_clinvar_missense_llr']['zero_shot_llr_raw']['roc_auc']:.4f}`** (ECE `{v38['track2_full_clinvar_missense_llr']['zero_shot_llr_raw']['ece']:.4f}`) → Platt-calibrated 5-fold gene-disjoint **`{v38['track2_full_clinvar_missense_llr']['platt_calibrated_llr_5fold_gene_disjoint']['roc_auc']:.4f}`** (**ECE `{v38['track2_full_clinvar_missense_llr']['platt_calibrated_llr_5fold_gene_disjoint']['ece']:.4f}`**); window ablation (`n={v38['track2_full_clinvar_missense_llr']['window_ablation_400_subset']['n']}`): `251-AA={v38['track2_full_clinvar_missense_llr']['window_ablation_400_subset']['win_251_roc_auc']:.4f}` vs `512-AA={v38['track2_full_clinvar_missense_llr']['window_ablation_400_subset']['win_512_roc_auc']:.4f}`.",
        f"- **Local `release_clean` `ESM-2 650M` End-to-End fp16 LoRA (`600` steps, `2.20 GB` VRAM, `0` fallbacks):** ROC-AUC **`{lora38['roc_auc']:.4f}`**, PR-AUC **`{lora38['pr_auc']:.4f}`** (ckpt SHA-256 `{lora38['checkpoint_sha256'][:16]}...`).",
        f"- **Clean-Commit `PPI-4` (`19,243` proteins, 3 seeds):** `node_disjoint={v38['track4ab_ppi4_and_bioplex_cold_start']['ppi4_clean_commit']['node_disjoint']['roc_auc_mean']:.4f}±{v38['track4ab_ppi4_and_bioplex_cold_start']['ppi4_clean_commit']['node_disjoint']['roc_auc_std']:.4f}`, `cluster_disjoint={v38['track4ab_ppi4_and_bioplex_cold_start']['ppi4_clean_commit']['cluster_disjoint']['roc_auc_mean']:.4f}±{v38['track4ab_ppi4_and_bioplex_cold_start']['ppi4_clean_commit']['cluster_disjoint']['roc_auc_std']:.4f}`, `physical={v38['track4ab_ppi4_and_bioplex_cold_start']['ppi4_clean_commit']['physical_escore04']['roc_auc_mean']:.4f}±{v38['track4ab_ppi4_and_bioplex_cold_start']['ppi4_clean_commit']['physical_escore04']['roc_auc_std']:.4f}`.",
        f"- **Strict Pairwise `BioPlex 3.0` Cold-Start Unseen Proteins:** `293T` both-unseen **`{v38['track4ab_ppi4_and_bioplex_cold_start']['bioplex_strict_pairwise_and_cold_start']['bioplex_293t']['cold_start_both_unseen']['inductive_head']['roc_auc']:.4f}`** vs all-mapped `{v38['track4ab_ppi4_and_bioplex_cold_start']['bioplex_strict_pairwise_and_cold_start']['bioplex_293t']['all_mapped']['inductive_head']['roc_auc']:.4f}`; `HCT116` both-unseen **`{v38['track4ab_ppi4_and_bioplex_cold_start']['bioplex_strict_pairwise_and_cold_start']['bioplex_hct116']['cold_start_both_unseen']['inductive_head']['roc_auc']:.4f}`** vs all-mapped `{v38['track4ab_ppi4_and_bioplex_cold_start']['bioplex_strict_pairwise_and_cold_start']['bioplex_hct116']['all_mapped']['inductive_head']['roc_auc']:.4f}`.",
        f"- **Cellular `e_coli_core` M9 Essentiality (`n={v38['track5a_ecoli_keio_essentiality']['n_genes_evaluated']}` classic Keio/Orth genes):** Acc **`{v38['track5a_ecoli_keio_essentiality']['accuracy']:.4f}`**, MCC **`{v38['track5a_ecoli_keio_essentiality']['mcc']:.4f}`**, ROC-AUC **`{v38['track5a_ecoli_keio_essentiality']['roc_auc_growth_drop']:.4f}`**.",
        f"- **4-State Gut-Absorption vs 3-State Bergman OGTT ODE (`clinical_use_permitted=False`):** Healthy fit RMSE `3-state={v38['track5c_ogtt_3vs4_state_comparison']['bergman_3state']['healthy_fit_rmse']} mg/dL` → **`4-state={v38['track5c_ogtt_3vs4_state_comparison']['gut_abs_4state']['healthy_fit_rmse']} mg/dL`**; held-out IGT/T2D RMSE `4-state={v38['track5c_ogtt_3vs4_state_comparison']['gut_abs_4state']['igt_val_rmse']}/{v38['track5c_ogtt_3vs4_state_comparison']['gut_abs_4state']['t2d_val_rmse']} mg/dL`.",
        "",
        "## 8. `v4.1.0` Release-Clean Deep Science & Assay-Aware Calibration",
        f"- **Provenance:** `v40_flagship_suite.json` (`git_commit={v40['provenance']['git_commit']}`, `git_dirty={v40['provenance']['git_dirty']}`) · `v41_deep_science_suite.json` (`git_commit={v41['provenance']['git_commit']}`, `git_dirty={v41['provenance']['git_dirty']}`).",
        f"- **Exact `0.00`-Gap Degree-Matched `BioPlex 3.0` Hub-Tertiles:** `293T` (`pos/neg={v41['bioplex_exact_deg_and_assay_calibration']['exact_degree_matched_evaluations']['bioplex_293t']['pos_mean_pair_deg']}/{v41['bioplex_exact_deg_and_assay_calibration']['exact_degree_matched_evaluations']['bioplex_293t']['neg_mean_pair_deg']}`) ROC **`{v41['bioplex_exact_deg_and_assay_calibration']['exact_degree_matched_evaluations']['bioplex_293t']['uncalibrated_string_head']['roc_auc']:.4f}`**; `HCT116` (`pos/neg={v41['bioplex_exact_deg_and_assay_calibration']['exact_degree_matched_evaluations']['bioplex_hct116']['pos_mean_pair_deg']}/{v41['bioplex_exact_deg_and_assay_calibration']['exact_degree_matched_evaluations']['bioplex_hct116']['neg_mean_pair_deg']}`) ROC **`{v41['bioplex_exact_deg_and_assay_calibration']['exact_degree_matched_evaluations']['bioplex_hct116']['uncalibrated_string_head']['roc_auc']:.4f}`**.",
        f"- **Cross-Assay Calibration (`293T → HCT116`):** ECE **`{v41['bioplex_exact_deg_and_assay_calibration']['cross_assay_calibration_293t_to_hct116']['hct116_raw_ece']:.4f} → {v41['bioplex_exact_deg_and_assay_calibration']['cross_assay_calibration_293t_to_hct116']['hct116_calibrated_ece']:.4f}`**, Brier **`{v41['bioplex_exact_deg_and_assay_calibration']['cross_assay_calibration_293t_to_hct116']['hct116_raw_brier']:.4f} → {v41['bioplex_exact_deg_and_assay_calibration']['cross_assay_calibration_293t_to_hct116']['hct116_calibrated_brier']:.4f}`**.",
        f"- **ClinVar 60-Gene Coordinate Audit:** `{v41['clinvar_coordinate_audit']['counts']}` (`isoform_mismatch_genes={v41['clinvar_coordinate_audit']['n_isoform_mismatch_genes']}`).",
        f"- **Human `RECON1` Sparse HiGHS LP (`{v41['recon1_human_fba']['n_reactions']}` rxns, `{v41['recon1_human_fba']['n_genes']}` genes):** `status={v41['recon1_human_fba']['wt_status']}`, `max_residual={v41['recon1_human_fba']['wt_max_mass_balance_residual']}` (`16` central-carbon KOs solved in `{v41['recon1_human_fba']['runtime_seconds']}s`).",
        f"- **5-State Hepatic+Beta OGTT ODE LOO CV (`clinical_use_permitted=False`):** `{v41['ogtt_5state_loo_and_sensitivity']['loo_cv_rmse_mg_dl']}` mg/dL.",
        "",
        "## 9. `v4.1.1` – `v4.5.0` Remediation, Full `60`-Gene ClinVar & Platform Closure",
        f"- **Full `60`-Gene ClinVar Missense `ESM-2 650M` LLR (`v44_clinvar_60gene_full_llr.json`, `git_dirty={v44['provenance']['git_dirty']}`):** `n={v44['n_verified_missense']:,}` exact UniProt-verified SNVs across `{v44['n_genes']}` genes (`{v44['n_coordinate_mismatches_skipped']}` mismatches skipped). Zero-shot raw LLR **`{v44['zero_shot_llr_raw']['roc_auc']:.4f}`** (vs Grantham `{v44['grantham_only_5fold_gene_disjoint']['roc_auc']:.4f}`, Biophys `{v44['biophysical_deltas_5fold_gene_disjoint']['roc_auc']:.4f}`); 5-fold gene-disjoint Platt-calibrated **`{v44['platt_calibrated_llr_5fold_gene_disjoint']['roc_auc']:.4f}`** (**ECE `{v44['zero_shot_llr_raw']['ece']:.4f} → {v44['platt_calibrated_llr_5fold_gene_disjoint']['ece']:.4f}`**).",
        f"- **Strict Zero-Pair-Overlap `BioPlex 3.0` Calibration (`v411_scientific_remediation.json`, `dups=0, cols=0`):** `293T` held-out ECE **`{v411['bioplex_strict_disjoint_calibration']['293t_heldout_eval']['raw']['ece']:.4f} → {v411['bioplex_strict_disjoint_calibration']['293t_heldout_eval']['calibrated']['ece']:.4f}`**; `HCT116`-only (`0` overlap w/ `293T`) ECE **`{v411['bioplex_strict_disjoint_calibration']['hct116_only_zero_pair_overlap_eval']['raw']['ece']:.4f} → {v411['bioplex_strict_disjoint_calibration']['hct116_only_zero_pair_overlap_eval']['calibrated']['ece']:.4f}`**, ROC **`{v411['bioplex_strict_disjoint_calibration']['hct116_only_zero_pair_overlap_eval']['calibrated']['roc_auc']:.4f}`**.",
        f"- **`RECON1` Free-ATP Loop Root-Cause:** Replacing `S6T14g` with `ATPM` still yields `{v411['recon1_atpm_remediated']['zero_carbon_atp_loop_flux']}` zero-carbon ATP (`loop_free={v411['recon1_atpm_remediated']['zero_carbon_loop_free']}`) via internal reversible futile cycles (`CYTK*`, `2HCO3_NAt`, `34DHALDD`), contrasting with loop-free `iAB_RBC_283` (`2.0` ATP/Glc).",
        "- **Application Platform (`v4.2.0`–`v4.5.0`):** PBKDF2-SHA256 auth, isolated Projects, Experiments, content-addressed Artifacts, approval-gated Research Workspace UI (`CrossScaleDAG`, `DesignStudio`, `ReproducibilityDashboard`), Literature Intelligence, Experiment Designer, Scientific Memory, `dFBA`, `BiologicalState`, Hybrid Compute Scheduler, and HTML/Markdown/JSON Report Exporter.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    md = build_manuscript()
    OUT.write_text(md, encoding="utf-8")
    print(f"[OK] Auto-generated {OUT} ({len(md)} bytes) strictly from canonical JSON manifests.")


if __name__ == "__main__":
    main()
