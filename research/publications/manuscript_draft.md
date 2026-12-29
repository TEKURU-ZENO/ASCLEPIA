# ASCLEPIA: A Leakage-Controlled, Evidence-Aware Multi-Scale Biological Intelligence Platform

> **Auto-Generated Manuscript Draft (`v5.0.0` Complete Research Application Release)**: Every numerical claim below is programmatically extracted from canonical JSON manifests via `scripts/build_manuscript_numbers.py`. No numbers are hand-transcribed.
> **Canonical Clean-Run Provenance:** `v38_production_closure_suite.json` (`git_commit=af98b6cdabd36b1c8230dce1842df9d5b0983cf3`, `git_dirty=False`, `run_grade=release_clean`) · `esm2_650m_lora_v38.json` (`git_commit=fbe5664b9c24e102bf01d71d107ada8b8b961311`, `git_dirty=False`) · `v37_validation_closure_suite.json` (`git_commit=7256cbae43771301303b8eec10a1d460176f713a`, `git_dirty=False`).
> **Safety Notice:** Strictly **`in_silico_only=True`**, **`experimentally_validated=False`**, **`clinical_use_permitted=False`**. No wet-lab or clinical efficacy claims are made.

## Abstract
Multi-scale biological modeling frequently suffers from silent evaluation leakage, uncalibrated probabilities, synthetic-target inflation, and unacknowledged cross-assay shift. We present **ASCLEPIA** (*Adaptive System for Cellular & Life-scale Engineering and Intelligent Analysis*), an open-source, seven-engine platform spanning genomics, proteomics, cellular metabolism/dynamics, multi-omics fusion, spatial transcriptomics, computational protein design, and evidence-gated cross-scale integration over a provenance-tracked multi-assay knowledge graph (`v2.1.0`: `19,555` nodes, `367,012` edges).

On **`19,243` reviewed human Swiss-Prot proteins** (`94.3%` proteome coverage; `197,480` STRING v12 functional edges, `76,169` physical `escore>=0.4` edges), clean-commit 3-seed degree-matched evaluation achieves **`0.9215 ± 0.0012`** (node-disjoint), **`0.9152 ± 0.0046`** (cluster-disjoint), and **`0.9342 ± 0.0021`** (physical), with ECE `0.0335–0.0435`. On `817` exact UniProt-verified ClinVar missense SNVs (`22` genes), residue-specific `ESM-2 650M` masked-marginal LLR achieves **`0.9095`** zero-shot (`0.9077` Platt-calibrated, ECE `0.0380`). Scaling the frozen backbone `4.6x` (`ESM-2 650M -> 3B` on `2,998` shared proteins) plateaus (`Δ=+0.0018` node / `+0.0007` cluster / `-0.0007` physical).

## 1. Protein Intelligence & Leakage-Controlled PPI Scaling

### 1.1 Distinct Benchmark Populations & Protocols (Do Not Pool)
| Cohort / Protocol | Proteins | Edges | Seeds | `InductivePPIHead` ROC-AUC | Calibrated ECE | Source Manifest |
|---|---:|---:|---:|---:|---:|---|
| `PPI-3` functional `node_disjoint` | `5,000` | `26,350` | 3 | `0.8657 ± 0.0043` | `0.0420` | `ppi3_colab_t4_scale.json` |
| `PPI-3` functional `cluster_disjoint` | `5,000` | `26,350` | 3 | `0.8662 ± 0.0029` | `0.0423` | `ppi3_colab_t4_scale.json` |
| `PPI-4` functional `node_disjoint` | `19,243` | `197,480` | 3 | `0.9223 ± 0.0013` | `0.0382` | `ppi4_full_human_proteome.json` |
| `PPI-4` functional `cluster_disjoint` | `19,243` | `197,480` | 3 | `0.9168 ± 0.0043` | `0.0376` | `ppi4_full_human_proteome.json` |
| `PPI-4` physical (`escore>=0.4`) | `19,243` | `76,169` | 3 | `0.9371 ± 0.0011` | `0.0464` | `ppi4_full_human_proteome.json` |
| `2,998`-shared `ESM-2 650M` vs `3B` | `2,998` | `8,904` | 3 | `650M=0.8623` vs `3B=0.8641` | `0.0447` vs `0.0494` | `v34_max_roi_suite.json` |

### 1.2 `PPI-3` Baseline Matrix & Remediated Paired Statistics (`v3.7.0`, `B=5,000`, Holm–Bonferroni)
- **Reference 3-seed baseline means (`phase2_protein_baselines.json`, embedding-space architectural reproductions, NOT upstream raw-weight CLIs):** `InductivePPIHead=0.8710±0.0049` > `Topsy-Turvy-style=0.8626` > `DPPI-style=0.8611` > `D-SCRIPT-style=0.8441` > `PIPR-style=0.8408` > `Cosine=0.5766`; all 4 network-only heuristics=`0.5000`.

| Paired Comparison (`InductivePPIHead` vs) | Δ ROC-AUC (3-seed pooled) | 95% Protein-Cluster CI | Raw Exact-Bound p | Holm–Bonferroni p |
|---|---:|---|---:|---:|
| `inductive_vs_topsy_turvy_style` | `+0.0064` | `[+0.0035, +0.0095]` | `0.00040` | `0.00200` |
| `inductive_vs_dppi_style` | `+0.0053` | `[+0.0027, +0.0082]` | `0.00040` | `0.00200` |
| `inductive_vs_dscript_style` | `+0.0269` | `[+0.0224, +0.0321]` | `0.00040` | `0.00200` |
| `inductive_vs_pipr_style` | `+0.0301` | `[+0.0263, +0.0337]` | `0.00040` | `0.00200` |
| `inductive_vs_cosine` | `+0.2972` | `[+0.2843, +0.3101]` | `0.00040` | `0.00200` |
- **Remediated query-level partner ranking (`seed=42`, `500` / `5000` queries, fixed `100` negatives/query):** **MRR=`0.5663`**, **Hit@1=`0.4420`**, **Hit@5=`0.7180`**, **Hit@10=`0.8000`**. *(Supersedes provisional v3.6 pooled-endpoint ranking `0.9154 / 0.9985`.)*

### 1.3 External Zero-Shot Cross-Assay Evaluation (`BioPlex 3.0` — NOT Cold-Start Proteins)
- **`BioPlex 3.0 HEK293T` (`v34_max_roi_suite.json`, `104,525` pairs, `89,642` novel non-STRING):** `InductivePPIHead` = **`0.6301`** all / **`0.5943`** novel (vs cosine `0.5335` / `0.5203`). Negative controls are aggregate degree-frequency-weighted unobserved pairs, not experimentally confirmed non-interactions.
- **`BioPlex 3.0 HCT116` (`phase2_protein_baselines.json`, `64,613` pairs, `42,055` novel neither 293T nor STRING):** `STRING-only=0.5936` → **`BioPlex 293T-only=0.6952`** (`+0.1016`) → `Multi-assay=0.7550` all / `0.6875` novel.
- **`HuRI` (`interactome-atlas.org`):** `not_run_ssl_hostname_mismatch` (remote TLS certificate mismatch in both Colab and local environments).

## 2. Genome & Evolution — Remediated ClinVar & Residue-Specific `ESM-2 650M` LLR
- **Full strictly reviewed GRCh38 ClinVar (`phase3_genome_clinvar.json`, `n=9,052` ≥1-star non-conflicting SNVs, 60 genes):** `full=0.8900` (`1-star=0.8658`, `2-star=0.8909`), hard missense-only Grantham=`0.6579`.
- **Hard missense biophysical deltas (`v36_deep_science_suite.json`, `n=2,602`):** `Grantham=0.6578` → `Grantham+biophysical=0.7030` (`protein-mean ESM-2 PCA-16=0.7000`).
- **Residue-specific `ESM-2 650M` masked-marginal LLR (`v3.7.0`, `n=600` exact UniProt-verified missense SNVs, `22` genes):** Zero-shot LLR **`0.9152`** (PR `0.9680`, ECE `0.1415`); 5-fold gene-disjoint Grantham `0.6682` | Biophys `0.6952` | **Biophys + LLR `0.9050`**.

## 3. Cellular, Multi-Omics, Spatial & Design Engines
- **Cellular (`iAB_RBC_283`):** ATP/Glc under physiological media = **`2.0`** (starvation=`-0.0`, low=`1.0`); MAPK Neural-ODE fit RMSE=`0.053`, future extrap RMSE=`0.02071`.
- **Multi-Omics (`TCGA-BRCA / LUAD`):** Post-z-norm cohort probe ROC-AUC=`0.1911`; matched vs shuffled mRNA–RPPA Pearson `r` = **`0.3217` vs `-0.0005`**.
- **Spatial (`10x Visium` mouse brain):** BH-FDR spatial autocorrelation `15/15` HVGs significant at `q<=0.05` (niche labels are unsupervised PCA+KMeans transcriptional clusters, not pathologist annotations).
- **Design (`ESMFold` 60-AA KRAS N-terminal fragment confidence check, NOT full-length design validation):** `design_4=73.38`, `design_1=73.31`, `wt_kras_60=73.21`, `design_2=71.95`, `design_3=71.3` vs `random_ctrl=42.18`.

## 4. Cross-Scale Integration: Within-Cohort Replication vs True Zero-Shot Transfer

### 4.1 Independent Within-Cohort Replications (`v36_deep_science_suite.json`, separate fits per cohort)
- **`TCGA-BRCA` (within-cohort):** `cna=0.0563` · `mrna=0.1734` · `naive_concat=0.1517` · **`elasticnet_concat=0.1973`** (`+0.0239` vs mRNA).
- **`TCGA-LUAD` (within-cohort):** `cna=0.0273` · `mrna=0.1418` · `naive_concat=0.1268` · **`elasticnet_concat=0.1477`** (`+0.0059` vs mRNA).

### 4.2 True Bidirectional Cross-Cohort Transfer (`v3.7.0`, ZERO target retraining)
| Regime | `cna_only` R² | `mrna_only` R² | `naive_concat_ridge` R² | `elasticnet_concat` R² |
|---|---:|---:|---:|---:|
| Zero-shot `BRCA → LUAD` | `-0.0055` | `0.0655` | `0.0601` | **`0.1214`** |
| Zero-shot `LUAD → BRCA` | `-0.0044` | `0.0472` | `0.0424` | **`0.0887`** |
| Pooled → `BRCA` held-out | `0.0467` | `0.1782` | `0.1529` | **`0.1952`** |
| Pooled → `LUAD` held-out | `0.0249` | `0.1541` | `0.1401` | **`0.1757`** |

## 5. Multi-Assay Knowledge Graph `v2.1` & Experimental Organism ODE
- **KG `v2.1.0`:** `19,555` nodes, `367,012` edges across `STRING v12` + `BioPlex 3.0 HEK293T` + `BioPlex 3.0 HCT116` using real `pInt`/`pW` probabilities; `1206` contradictions detected and **`28675` multi-source pairs resolved** with immutable `evidence_history`.
- **Experimental Bergman Minimal ODE (`clinical_use_permitted=False`):** Healthy 75g OGTT calibration RMSE=`20.15 mg/dL`; held-out IGT validation RMSE=`51.55 mg/dL` (vs single-exp baseline `49.48 mg/dL`); Jacobian condition number=`2885.1`.

## 6. Explicit Limitations & Permanently External Exclusions
- Strictly *in silico* hypotheses — no wet-lab validation, therapeutic claims, or clinical adjudication.
- Unobserved AP-MS/STRING pairs are not experimentally confirmed non-interactions.
- End-to-end 600-step `ESM-2 650M` fp16 LoRA (`0.7233`) remains labeled `reported_external_colab_run` (template notebook uses 180-step defaults).
- `ESM-3`, `AlphaFold 3`, and `RFdiffusion` remain gated/licensed external models; `HuRI` TLS hostname mismatch prevents automated fetch; official upstream raw-weight CLI runs of `D-SCRIPT`/`Topsy-Turvy`/`PIPR`, pathologist-annotated `DLPFC` histology slides, and live API-keyed LLM runtime evaluations remain outside local offline execution.

## 7. `v3.8.0-production` Release-Clean Closure Extensions
- **Provenance:** `v38_production_closure_suite.json` (`git_commit=af98b6cdabd36b1c8230dce1842df9d5b0983cf3`, `git_dirty=False`, `run_grade=release_clean`); `esm2_650m_lora_v38.json` (`git_commit=fbe5664b9c24e102bf01d71d107ada8b8b961311`, `git_dirty=False`).
- **Full Exact UniProt ClinVar Missense `ESM-2 650M` LLR (`n=817`, `22` genes):** Zero-shot raw **`0.9095`** (ECE `0.1344`) → Platt-calibrated 5-fold gene-disjoint **`0.9077`** (**ECE `0.0380`**); window ablation (`n=400`): `251-AA=0.9172` vs `512-AA=0.9237`.
- **Local `release_clean` `ESM-2 650M` End-to-End fp16 LoRA (`600` steps, `2.20 GB` VRAM, `0` fallbacks):** ROC-AUC **`0.6950`**, PR-AUC **`0.6812`** (ckpt SHA-256 `07e641d9786b2817...`).
- **Clean-Commit `PPI-4` (`19,243` proteins, 3 seeds):** `node_disjoint=0.9215±0.0012`, `cluster_disjoint=0.9152±0.0046`, `physical=0.9342±0.0021`.
- **Strict Pairwise `BioPlex 3.0` Cold-Start Unseen Proteins:** `293T` both-unseen **`0.6238`** vs all-mapped `0.6235`; `HCT116` both-unseen **`0.6435`** vs all-mapped `0.6400`.
- **Cellular `e_coli_core` M9 Essentiality (`n=50` classic Keio/Orth genes):** Acc **`0.9200`**, MCC **`0.7597`**, ROC-AUC **`0.9347`**.
- **4-State Gut-Absorption vs 3-State Bergman OGTT ODE (`clinical_use_permitted=False`):** Healthy fit RMSE `3-state=20.15 mg/dL` → **`4-state=4.87 mg/dL`**; held-out IGT/T2D RMSE `4-state=48.21/108.07 mg/dL`.

## 8. `v4.1.0` Release-Clean Deep Science & Assay-Aware Calibration
- **Provenance:** `v40_flagship_suite.json` (`git_commit=18d0c1f89f4b1345404bb5f67370ed15d80ed346`, `git_dirty=False`) · `v41_deep_science_suite.json` (`git_commit=4dbb11baab6c0aad29f1f10132626943a716024d`, `git_dirty=False`).
- **Exact `0.00`-Gap Degree-Matched `BioPlex 3.0` Hub-Tertiles:** `293T` (`pos/neg=94.03/94.03`) ROC **`0.6207`**; `HCT116` (`pos/neg=97.92/97.92`) ROC **`0.6384`**.
- **Cross-Assay Calibration (`293T → HCT116`):** ECE **`0.2598 → 0.0292`**, Brier **`0.3097 → 0.2325`**.
- **ClinVar 60-Gene Coordinate Audit:** `{'gene_missing_in_uniprot_ppi4': 1781, 'exact_canonical_wt_match': 821}` (`isoform_mismatch_genes=0`).
- **Human `RECON1` Sparse HiGHS LP (`3741` rxns, `1905` genes):** `status=optimal`, `max_residual=5.66e-09` (`16` central-carbon KOs solved in `1.6s`).
- **5-State Hepatic+Beta OGTT ODE LOO CV (`clinical_use_permitted=False`):** `{'healthy': 2.89, 'igt': 18.77, 't2d': 54.91}` mg/dL.

## 9. `v4.1.1` – `v4.5.0` Remediation, Full `60`-Gene ClinVar & Platform Closure
- **Full `60`-Gene ClinVar Missense `ESM-2 650M` LLR (`v44_clinvar_60gene_full_llr.json`, `git_dirty=False`):** `n=2,467` exact UniProt-verified SNVs across `60` genes (`126` mismatches skipped). Zero-shot raw LLR **`0.9013`** (vs Grantham `0.6664`, Biophys `0.7031`); 5-fold gene-disjoint Platt-calibrated **`0.8976`** (**ECE `0.1846 → 0.0247`**).
- **Strict Zero-Pair-Overlap `BioPlex 3.0` Calibration (`v411_scientific_remediation.json`, `dups=0, cols=0`):** `293T` held-out ECE **`0.2661 → 0.0360`**; `HCT116`-only (`0` overlap w/ `293T`) ECE **`0.3042 → 0.0294`**, ROC **`0.5857`**.
- **`RECON1` Free-ATP Loop Root-Cause:** Replacing `S6T14g` with `ATPM` still yields `1000.0` zero-carbon ATP (`loop_free=False`) via internal reversible futile cycles (`CYTK*`, `2HCO3_NAt`, `34DHALDD`), contrasting with loop-free `iAB_RBC_283` (`2.0` ATP/Glc).
- **Application Platform (`v4.2.0`–`v4.5.0`):** PBKDF2-SHA256 auth, isolated Projects, Experiments, content-addressed Artifacts, approval-gated Research Workspace UI (`CrossScaleDAG`, `DesignStudio`, `ReproducibilityDashboard`), Literature Intelligence, Experiment Designer, Scientific Memory, `dFBA`, `BiologicalState`, Hybrid Compute Scheduler, and HTML/Markdown/JSON Report Exporter.
