"""Reproducible full-platform benchmark suite and model/dataset registry populator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from core.monitoring.tracker import ExperimentTracker
from core.registry.dataset_registry import DatasetMetadata, DatasetRegistry
from core.registry.model_registry import ModelCard, ModelRegistry
from core.schemas.contracts import EngineInput
from engines.cellular_engine import CellularSimulationEngine
from engines.design_engine import BiologicalDesignEngine
from engines.genome_engine import GenomeEvolutionEngine
from engines.integration_engine import IntegrationEngine
from engines.multiomics_engine import MultiOmicsEngine
from engines.protein_engine import ProteinIntelligenceEngine
from engines.tissue_engine import SpatialTissueEngine
from models.integration import CrossScalePredictor


def run_all() -> dict:
    seed = 42
    tracker = ExperimentTracker(ROOT / "experiments" / "results")
    run = tracker.start_run("asclepia_v1_benchmarks", "full_suite_seed42", params={"seed": seed})

    dreg = DatasetRegistry(ROOT / "data" / "registry" / "datasets.json")
    mreg = ModelRegistry(ROOT / "data" / "registry" / "models.json")

    # Register reference fixtures
    dreg.register(
        DatasetMetadata(
            dataset_id="asclepia_ref_proteins_v0.2",
            name="ASCLEPIA Reference Signaling Proteins & PPI Fixture",
            version="0.2.0",
            source="public_domain_curated_fixture (UniProt/STRING IDs)",
            license="Apache-2.0",
            scale="proteome",
            format="json",
            path=str(ROOT / "data" / "external" / "reference_proteins.json"),
            n_samples=16,
            is_synthetic_or_fixture=True,
            description="Minimal 16-protein human signaling fixture for offline testing and benchmarking.",
        )
    )
    dreg.register(
        DatasetMetadata(
            dataset_id="asclepia_ref_cds_v0.3",
            name="ASCLEPIA Canonical CDS Hotspot Fixture",
            version="0.3.0",
            source="public_domain_curated_fixture (GRCh38/Ensembl)",
            license="Apache-2.0",
            scale="genome",
            format="json",
            path=str(ROOT / "data" / "external" / "reference_cds.json"),
            n_samples=3,
            is_synthetic_or_fixture=True,
            description="Canonical KRAS exon 2 and TP53/BRAF hotspot CDS windows for variant-effect tests.",
        )
    )

    # 1. Protein PPI (GraphSAGE vs GAT vs Cosine Baseline)
    prot_eng = ProteinIntelligenceEngine()
    ppi_sage = prot_eng.run(EngineInput(task="ppi_train_eval", payload={"architecture": "graphsage", "epochs": 60}, seed=seed))
    ppi_gat = prot_eng.run(EngineInput(task="ppi_train_eval", payload={"architecture": "gat", "epochs": 60}, seed=seed))

    # 2. Genome Variant Annotation
    gen_eng = GenomeEvolutionEngine()
    g_kras = gen_eng.run(EngineInput(task="annotate_variant", payload={"gene": "KRAS", "cds_pos": 35, "ref": "G", "alt": "A"}, seed=seed))

    # 3. Cellular FBA + KO + ODE
    cell_eng = CellularSimulationEngine()
    c_wt = cell_eng.run(EngineInput(task="fba", payload={}, seed=seed))
    c_dko = cell_eng.run(EngineInput(task="gene_knockout", payload={"knockout_genes": ["HK1", "HK2"]}, seed=seed))
    c_ode_mut = cell_eng.run(EngineInput(task="ode_simulate", payload={"ras_constitutive_boost": 0.8}, seed=seed))

    # 4. Multi-Omics PoE-VAE vs Baselines
    mo_eng = MultiOmicsEngine()
    mo_res = mo_eng.run(EngineInput(task="integrate", payload={"n_samples": 120, "epochs": 80}, seed=seed))

    # 5. Spatial Tissue GCN vs NonSpatialMLP
    tis_eng = SpatialTissueEngine()
    tis_res = tis_eng.run(EngineInput(task="analyze", payload={"grid_size": 10, "epochs": 70}, seed=seed))

    # 6. Biological Design
    des_eng = BiologicalDesignEngine()
    des_res = des_eng.run(EngineInput(task="generate_candidates", payload={"preserved_motif": "GAGGVGKS", "n_candidates": 6, "generations": 10}, seed=seed))

    # 7. Cross-Scale Integration + Ablation (Independent vs Integrated)
    int_eng = IntegrationEngine()
    cs_res = int_eng.run(EngineInput(task="mutation_to_phenotype", payload={"gene": "KRAS", "cds_pos": 35, "ref": "G", "alt": "A", "include_multiomics": False, "include_tissue": False}, seed=seed))

    rng = np.random.default_rng(seed)
    g_feat = rng.normal(size=(120, 6))
    p_feat = rng.normal(size=(120, 6))
    c_feat = rng.normal(size=(120, 6))
    y_pheno = 1.1 * g_feat[:, 0] + 0.9 * p_feat[:, 1] + 1.3 * c_feat[:, 2] + 0.6 * g_feat[:, 0] * p_feat[:, 1] + rng.normal(scale=0.35, size=120)
    ablation = CrossScalePredictor().compare_independent_vs_integrated(
        {"genome": g_feat, "protein": p_feat, "cellular": c_feat}, y_pheno, seed=seed
    )

    # Register model cards with real measured metrics
    mreg.register(ModelCard(
        model_id="asclepia_ppi_graphsage_v0.2",
        name="GraphSAGE PPI Link Predictor",
        version="0.2.0",
        engine="protein_engine",
        category="task_specific",
        architecture="2-layer GraphSAGE + Symmetric Hadamard Head",
        training_dataset_ids=["asclepia_ref_proteins_v0.2"],
        split_strategy="node_disjoint",
        metrics={"roc_auc": ppi_sage.results["gnn_metrics"]["roc_auc"], "pr_auc": ppi_sage.results["gnn_metrics"]["pr_auc"], "baseline_cosine_roc_auc": ppi_sage.results["baseline_cosine_metrics"]["roc_auc"]},
        limitations=["Trained on 16-protein minimal fixture; requires full STRING/UniProt benchmarking."],
        intended_use="Research benchmark for leak-free PPI link prediction.",
    ))
    mreg.register(ModelCard(
        model_id="asclepia_poe_vae_infonce_v0.5",
        name="Multi-Omics PoE-VAE + InfoNCE",
        version="0.5.0",
        engine="multiomics_engine",
        category="task_specific",
        architecture="Product-of-Experts VAE + Symmetric InfoNCE Encoder",
        training_dataset_ids=["asclepia_synthetic_multiomics_v0.5"],
        split_strategy="heldout_cohort_25pct",
        metrics={"poe_vae_ari": float(mo_res.results["poe_vae"]["ari"]), "poe_vae_silhouette": float(mo_res.results["poe_vae"]["silhouette"]), "retrieval_recall_at_1": mo_res.results["contrastive_retrieval"]["recall_at_1"], "retrieval_recall_at_5": mo_res.results["contrastive_retrieval"]["recall_at_5"]},
        limitations=["Evaluated on synthetic matched 4-omics cohort; validate on TCGA/ROSMAP before biological claims."],
        intended_use="Cross-modal representation learning research.",
    ))
    mreg.register(ModelCard(
        model_id="asclepia_spatial_gcn_v0.6",
        name="Spatial Domain GCN",
        version="0.6.0",
        engine="tissue_engine",
        category="task_specific",
        architecture="2-layer GCNConv on k-NN spatial graph",
        training_dataset_ids=["asclepia_synthetic_visium_v0.6"],
        split_strategy="heldout_spot_30pct",
        metrics={"gcn_test_accuracy": tis_res.results["spatial_gcn_test_accuracy"], "mlp_baseline_accuracy": tis_res.results["non_spatial_mlp_test_accuracy"]},
        limitations=["Isotropic 2-hop GCN can oversmooth thin boundary niches; validate on real 10x Visium data."],
        intended_use="Spatial transcriptomics domain classification benchmark.",
    ))
    mreg.register(ModelCard(
        model_id="asclepia_cross_scale_integrator_v0.9",
        name="Cross-Scale Evidence-Aware Integrator",
        version="0.9.0",
        engine="integration_engine",
        category="integration",
        architecture="Typed Contract DAG + Monte Carlo Uncertainty Propagation",
        training_dataset_ids=["asclepia_ref_proteins_v0.2", "asclepia_ref_cds_v0.3"],
        split_strategy="scenario_validation",
        metrics={"integrated_ablation_r2": ablation["integrated_r2"], "best_single_scale_r2": ablation["best_single_scale_r2"], "integration_gain_r2": ablation["integration_gain_r2"]},
        limitations=["Organism-scale physiological modeling is explicitly unsupported."],
        intended_use="Cross-scale computational hypothesis exploration.",
    ))

    report = {
        "benchmark_version": "1.0.0",
        "seed": seed,
        "protein_engine": {
            "graphsage": ppi_sage.results["gnn_metrics"],
            "gat": ppi_gat.results["gnn_metrics"],
            "cosine_baseline": ppi_sage.results["baseline_cosine_metrics"],
        },
        "genome_engine": {
            "kras_g12d": g_kras.results["variant_annotation"],
            "impact_prediction": g_kras.results["impact_prediction"],
        },
        "cellular_engine": {
            "fba_wt_biomass": c_wt.results["objective_value"],
            "fba_mass_balance_residual": c_wt.results["mass_balance_max_residual"],
            "hk1_hk2_double_ko_fitness": c_dko.results["relative_fitness"],
            "ode_mut_erk_steady_state": c_ode_mut.results["steady_state"]["ERK_active"],
        },
        "multiomics_engine": {
            "poe_vae": mo_res.results["poe_vae"],
            "contrastive_retrieval": mo_res.results["contrastive_retrieval"],
            "baselines": mo_res.results["baselines"],
        },
        "tissue_engine": {
            "gcn_accuracy": tis_res.results["spatial_gcn_test_accuracy"],
            "mlp_accuracy": tis_res.results["non_spatial_mlp_test_accuracy"],
            "spatial_gain": tis_res.results["spatial_gain"],
            "top_lr_interaction": tis_res.results["ligand_receptor_interactions"][0],
        },
        "design_engine": {
            "n_candidates": des_res.results["n_candidates"],
            "mean_novelty": des_res.results["mean_novelty"],
            "pairwise_diversity": des_res.results["pairwise_diversity"],
            "top_score": des_res.results["candidates"][0]["composite_rank_score"],
            "in_silico_only": des_res.in_silico_only,
        },
        "integration_engine": {
            "kras_g12d_propagated_impact": cs_res.results["propagated_impact_score"],
            "transitions": [t["status"] for t in cs_res.results["transitions"]],
            "ablation_independent_vs_integrated": ablation,
        },
    }

    out_path = ROOT / "experiments" / "results" / "benchmark_v1.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    tracker.log_metrics(
        run.run_id,
        {
            "ppi_sage_roc_auc": ppi_sage.results["gnn_metrics"]["roc_auc"],
            "multiomics_ari": float(mo_res.results["poe_vae"]["ari"]),
            "spatial_gcn_acc": tis_res.results["spatial_gcn_test_accuracy"],
            "ablation_integrated_r2": ablation["integrated_r2"],
            "ablation_gain_r2": ablation["integration_gain_r2"],
        },
    )
    tracker.log_artifact(run.run_id, str(out_path))
    tracker.finish_run(run.run_id)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_all()
