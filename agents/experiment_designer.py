"""v4.3.0: Structured Computational Experiment Designer with power/sample-size planning."""

from __future__ import annotations

import math
from typing import Any

from scipy.stats import norm


def estimate_two_sample_n(effect_size_d: float, *, alpha: float = 0.05, power: float = 0.80) -> int:
    """Normal-approximation per-group sample size for a two-sided two-sample z-test."""
    d = max(abs(float(effect_size_d)), 0.05)
    z_a = float(norm.ppf(1.0 - alpha / 2.0))
    z_b = float(norm.ppf(power))
    return int(math.ceil(2.0 * ((z_a + z_b) / d) ** 2))


def design_computational_experiment(
    *,
    objective: str,
    task_type: str = "variant_effect",
    expected_effect_size_d: float = 0.5,
    alpha: float = 0.05,
    power: float = 0.80,
    seed: int = 42,
) -> dict[str, Any]:
    """Produce a reproducible experiment specification with baselines, ablations & controls."""
    n_per_group = estimate_two_sample_n(expected_effect_size_d, alpha=alpha, power=power)
    t = task_type.lower()
    if t == "ppi":
        baselines = ["cosine_similarity", "degree_only_control", "dppi_style", "topsy_turvy_style"]
        ablations = ["node_disjoint", "homology_cluster_disjoint", "physical_only_escore04", "assay_aware_calibration"]
        controls = ["exact_degree_matched_negatives", "unseen_unseen_subgroup", "zero_overlap_external_assay"]
    elif t == "multiomics":
        baselines = ["cna_only", "mrna_only", "naive_concat_ridge"]
        ablations = ["elasticnet_concat", "leave_one_modality_out", "zero_shot_cross_cohort_transfer"]
        controls = ["shuffled_sample_pairing_negative_control", "patient_disjoint_split"]
    else:
        baselines = ["grantham_only", "biophysical_deltas"]
        ablations = ["zero_shot_esm2_650m_llr", "platt_calibrated_llr_gene_disjoint", "context_window_251_vs_512"]
        controls = ["synonymous_variant_zero_effect_control", "gene_disjoint_group_kfold"]

    return {
        "objective": objective,
        "task_type": t,
        "statistical_power_plan": {
            "expected_cohens_d": expected_effect_size_d,
            "alpha_two_sided": alpha,
            "target_power": power,
            "min_n_per_group": n_per_group,
        },
        "baselines": baselines,
        "ablations": ablations,
        "negative_controls": controls,
        "reproducibility_config": {
            "seeds": [seed, seed + 1, seed + 2],
            "require_clean_git": True,
            "require_sha256_dataset_and_checkpoint": True,
            "require_scientific_critic_pass": True,
        },
        "in_silico_only": True,
        "experimentally_validated": False,
    }
