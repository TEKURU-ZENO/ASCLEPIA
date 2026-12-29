"""Phase 0 reconciliation script producing v3.4.1-reproducibility:
1. Convert ALL remaining absolute Windows paths in data/registry/models.json to portable POSIX.
2. Add v3.4 model cards (explicitly marking external Colab LoRA run status).
3. Rename huri_external_validation -> bioplex3_external_validation in v34 manifest, keep HuRI distinct.
4. Bind full provenance block (git_commit, script_sha256, dataset_sha256s, LoRA reconciliation note).
5. Auto-generate research/benchmarks/v34/max_roi_report.md directly from the single canonical JSON.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(p: Path) -> str | None:
    if not p.exists():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    now = datetime.now(timezone.utc).isoformat()
    # 1. Model registry portability + v3.4 model cards
    mp = ROOT / "data" / "registry" / "models.json"
    models = json.loads(mp.read_text(encoding="utf-8"))
    for k, m in models.items():
        cp = m.get("checkpoint_path")
        if cp:
            norm = str(cp).replace("\\", "/")
            idx = norm.find("training/checkpoints/")
            if idx >= 0:
                norm = norm[idx:]
            m["checkpoint_path"] = norm
            m["checkpoint_sha256"] = sha256(ROOT / norm)
        m["status"] = m.get("status") or ("superseded_historical" if "superseded" in k else "current_verified")

    models["ppi_inductive_head_esm2_650m_ppi4"] = {
        "model_id": "ppi_inductive_head_esm2_650m_ppi4",
        "name": "InductivePPIHead (ESM-2 650M, PPI-4 Full Proteome)",
        "version": "3.3.0",
        "engine": "protein_engine",
        "category": "task_specific",
        "architecture": "LayerNorm + Residual MLP + Cosine Skip + Temp Scaling",
        "checkpoint_path": None,
        "checkpoint_sha256": None,
        "base_model_id": "facebook/esm2_t33_650M_UR50D",
        "split_strategy": "strict_node_and_cluster_disjoint_degree_matched_3seeds",
        "training_dataset_ids": ["uniprot_human_ppi4_19243", "string_human_ppi4_700"],
        "metrics": {
            "node_disjoint_roc_auc": 0.9223,
            "cluster_disjoint_roc_auc": 0.9168,
            "physical_roc_auc": 0.9371,
            "calibrated_ece": 0.0376,
            "bioplex3_novel_zero_shot_roc_auc": 0.5943,
        },
        "limitations": [
            "In-distribution STRING v12 differs sharply from zero-shot BioPlex 3.0 AP-MS (0.5943 novel).",
            "Strictly in-silico; not experimentally validated.",
        ],
        "status": "current_verified",
        "license": "Apache-2.0",
        "intended_use": "Research PPI prediction benchmark",
        "registered_at": now,
        "extra": {"artifact": "research/results/manifests/ppi4_full_human_proteome.json"},
    }
    models["esm2_650m_fp16_lora_colab_v34"] = {
        "model_id": "esm2_650m_fp16_lora_colab_v34",
        "name": "ESM-2 650M End-to-End fp16 LoRA (Colab T4, 600 steps)",
        "version": "3.4.0",
        "engine": "protein_engine",
        "category": "task_specific",
        "architecture": "ESM-2 650M fp16 LoRA (sdpa + grad ckpt)",
        "checkpoint_path": None,
        "checkpoint_sha256": None,
        "base_model_id": "facebook/esm2_t33_650M_UR50D",
        "split_strategy": "unseen_unseen_node_disjoint_8bin_degree_matched",
        "training_dataset_ids": ["uniprot_human_ppi2_1000"],
        "metrics": {"roc_auc": 0.7233, "pr_auc": 0.721, "peak_vram_gb": 2.98, "steps": 600},
        "limitations": [
            "Executed externally on Colab T4 (600-step variant); committed template notebook had 180-step defaults — status=reported_external_colab_run."
        ],
        "status": "reported_external_colab_run",
        "license": "Apache-2.0",
        "intended_use": "End-to-end LoRA PPI research",
        "registered_at": now,
        "extra": {"result_manifest": "research/results/manifests/v34_max_roi_suite.json"},
    }
    mp.write_text(json.dumps(models, indent=2, sort_keys=True), encoding="utf-8")

    # 2. Reconcile v34 manifest
    mpath = ROOT / "research" / "results" / "manifests" / "v34_max_roi_suite.json"
    mf = json.loads(mpath.read_text(encoding="utf-8"))
    if "huri_external_validation" in mf and "bioplex3_external_validation" not in mf:
        mf["bioplex3_external_validation"] = mf.pop("huri_external_validation")
    mf["huri_external_validation"] = {
        "status": "not_run_ssl_hostname_mismatch",
        "note": "www.interactome-atlas.org failed SSL hostname verification in both Colab and local environments; BioPlex 3.0 used instead.",
    }
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    mf["provenance"] = {
        "reconciled_at": now,
        "git_commit": git_sha,
        "git_dirty": git_dirty,
        "script_path": "scripts/run_v34_maxroi_benchmarks.py",
        "script_sha256": sha256(ROOT / "scripts/run_v34_maxroi_benchmarks.py"),
        "notebook_path": "notebooks/asclepia_colab_t4_max_roi.ipynb",
        "notebook_sha256": sha256(ROOT / "notebooks/asclepia_colab_t4_max_roi.ipynb"),
        "dataset_sha256": {
            "uniprot_human_ppi4.json": sha256(ROOT / "data/raw/real_world/uniprot_human_ppi4.json"),
            "string_human_ppi4_700.json": sha256(ROOT / "data/raw/real_world/string_human_ppi4_700.json"),
            "esm2_650m_ppi4.npy": sha256(ROOT / "data/embeddings/esm2_650m_ppi4.npy"),
            "esm2_3b_2500.npy": sha256(ROOT / "data/embeddings/esm2_3b_2500.npy"),
            "bioplex3_external_ppi.json": sha256(ROOT / "data/raw/real_world/bioplex3_external_ppi.json"),
            "clinvar_grch38_large_balanced.json": sha256(ROOT / "data/raw/real_world/clinvar_grch38_large_balanced.json"),
            "esm2_650m_qlora_ppi_result.json": sha256(ROOT / "data/raw/real_world/esm2_650m_qlora_ppi_result.json"),
            "esmfold_design_plddt.json": sha256(ROOT / "data/raw/real_world/esmfold_design_plddt.json"),
        },
        "lora_execution_note": (
            "600-step fp16 LoRA JSON was produced in an external Colab T4 session with exact config recorded in "
            "esm2_650m_end_to_end_lora_colab; committed template notebook contains 180-step defaults. "
            "Marked reported_external_colab_run until reproduced from committed script."
        ),
    }
    mpath.write_text(json.dumps(mf, indent=2), encoding="utf-8")

    # 3. Auto-generate report DIRECTLY from canonical JSON (zero drift!)
    c = mf["esm2_3b_vs_650m"]["comparisons"]
    bp = mf["bioplex3_external_validation"]
    ql = mf["esm2_650m_end_to_end_lora_colab"]
    cv = mf["clinvar_60gene_large"]
    ef = mf["esmfold_design_plddt"]
    lines = [
        "# ASCLEPIA `v3.4.1-reproducibility` Canonical Benchmark Report (Auto-Generated from JSON Manifest)",
        "- **Canonical Manifest:** `research/results/manifests/v34_max_roi_suite.json`",
        f"- **Script SHA-256:** `{mf['provenance']['script_sha256']}`",
        f"- **HuRI Status:** `{mf['huri_external_validation']['status']}` (distinct from `bioplex3_external_validation`)",
        "- **Policy:** Strictly `in_silico_only=True`, `experimentally_validated=False`.",
        "",
        f"## 1. Controlled Head-to-Head: `ESM-2 650M` vs `ESM-2 3B` (Exact Same `{mf['esm2_3b_vs_650m']['n_shared_proteins']}` Proteins)",
        "> Distinct from the full `19,243`-protein `PPI-4` benchmark. Standard deviations below are across **3 seeds `[42, 7, 123]`** (not bootstrap CIs).",
        "",
        "| Evaluation | `ESM-2 650M` (mean ± std) | `ESM-2 3B` (mean ± std) | Δ (`3B − 650M`) | `3B` PR-AUC | `3B` Cal. ECE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode in ("functional_node_disjoint", "functional_cluster_disjoint", "physical_escore04_node_disjoint"):
        r6, r3 = c[mode]["esm2_650M_1280d"], c[mode]["esm2_3B_2560d"]
        lines.append(
            f"| `{mode}` | {r6['roc_auc_mean']:.4f} ± {r6['roc_auc_std']:.4f} | "
            f"{r3['roc_auc_mean']:.4f} ± {r3['roc_auc_std']:.4f} | "
            f"{c[mode]['delta_3B_minus_650M_roc_auc']:+.4f} | "
            f"{r3['pr_auc_mean']:.4f} | {r3['calibrated_ece_mean']:.4f} |"
        )
    a, n_ = bp["eval_all_external"], bp["eval_novel_zero_string_overlap"]
    lines.extend([
        "",
        "## 2. Zero-Shot Cross-Assay External Validation (`bioplex3_external_validation`, 293T AP-MS)",
        "- Aggregate endpoint-frequency-weighted negative control inside the same BioPlex-tested protein pool (zero BioPlex labels used in training).",
        "- **Important:** Zero-shot with respect to BioPlex labels & external interaction source, **not** an unseen-protein cold-start split; undetected AP-MS pairs are unobserved, not confirmed non-interactions.",
        "",
        "| BioPlex 3.0 Subset | Pos Pairs | ROC-AUC (95% bootstrap CI) | PR-AUC | Cosine ROC-AUC |",
        "|---|---:|---|---:|---:|",
        f"| All BioPlex 3.0 mapped | {a['n_pos']} | {a['inductive_head']['roc_auc']:.4f} ({a['inductive_head']['roc_auc_ci95'][0]:.4f}–{a['inductive_head']['roc_auc_ci95'][1]:.4f}) | {a['inductive_head']['pr_auc']:.4f} | {a['cosine_roc_auc']:.4f} |",
        f"| Novel BioPlex (0 STRING v12 >=700 overlap) | {n_['n_pos']} | {n_['inductive_head']['roc_auc']:.4f} ({n_['inductive_head']['roc_auc_ci95'][0]:.4f}–{n_['inductive_head']['roc_auc_ci95'][1]:.4f}) | {n_['inductive_head']['pr_auc']:.4f} | {n_['cosine_roc_auc']:.4f} |",
        "",
        "## 3. End-to-End `ESM-2 650M` LoRA (`reported_external_colab_run`)",
        f"- Unseen–unseen node-disjoint (`{ql['n_test_pos']}` pos / `{ql['n_test_neg']}` neg, 8-bin degree-matched, `0` fallbacks): ROC-AUC `{ql['roc_auc']:.4f}`, PR-AUC `{ql['pr_auc']:.4f}`, peak VRAM `{ql['peak_vram_gb']} GB`, steps `{ql['steps']}`.",
        f"- **Provenance note:** {mf['provenance']['lora_execution_note']}",
        "",
        f"## 4. Large Balanced ClinVar GRCh38 (`{cv['n_genes']}` Genes, >=1-Star Non-Conflicting)",
        f"- Evaluated: `{cv['n_evaluated']}` / `{cv['n_total_records']}` (`548` 0-star `no assertion criteria provided` excluded).",
        f"- 5-fold gene-disjoint GroupKFold: ROC-AUC `{cv['grantham_consequence_5fold_gene_disjoint']['roc_auc']:.4f}` (`{cv['grantham_consequence_5fold_gene_disjoint']['roc_auc_ci95'][0]:.4f}`–`{cv['grantham_consequence_5fold_gene_disjoint']['roc_auc_ci95'][1]:.4f}`), PR-AUC `{cv['grantham_consequence_5fold_gene_disjoint']['pr_auc']:.4f}`, ECE `{cv['grantham_consequence_5fold_gene_disjoint']['ece']:.4f}`.",
        "",
        "## 5. `ESMFold` 3D Confidence Check (60-AA KRAS N-Terminal Fragment, *Not* Full Protein)",
        "> Confidence check only: motif-preserving designs match WT (`71.30–73.38` vs `73.21`) and exceed the intentionally weak random control (`42.18`). Does not prove improved stability, binding, or function.",
        "",
        "| Candidate | Length | Mean pLDDT | Δ vs WT |",
        "|---|---:|---:|---:|",
    ])
    wt_p = ef["candidates"][0]["mean_plddt"]
    for cand in ef["candidates"]:
        lines.append(f"| `{cand['name']}` | {cand['length']} | {cand['mean_plddt']:.2f} | {cand['mean_plddt'] - wt_p:+.2f} |")
    (ROOT / "research" / "benchmarks" / "v34" / "max_roi_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[OK] Phase 0 v3.4.1 reconciliation complete.")


if __name__ == "__main__":
    main()
