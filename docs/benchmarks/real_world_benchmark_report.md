# ASCLEPIA Real-World Public Dataset Benchmark Report

Generated reproducibly from public, open-access biological databases:
- Download script: [`scripts/download_real_datasets.py`](../../scripts/download_real_datasets.py)
- Benchmark runner: [`experiments/benchmarks/run_real_world_benchmarks.py`](../../experiments/benchmarks/run_real_world_benchmarks.py)
- Raw JSON results: [`experiments/results/real_world_benchmark_v1.json`](../../experiments/results/real_world_benchmark_v1.json)

> Raw downloaded datasets are kept under `data/raw/real_world/` (git-ignored) and registered with SHA-256 checksums, sources, and licenses in `data/registry/datasets.json`.

---

## 1. Engine 03 — BiGG Models `e_coli_core` (Orth et al., 2010)
- **Dataset**: 95 reactions, 72 metabolites, 137 genes, real boolean GPR rules.
- **Wild-type aerobic glucose FBA**:
  - ASCLEPIA HiGHS LP optimal growth rate: **`0.873922 hr⁻¹`**
  - Published reference growth rate: **`0.8739 hr⁻¹`** (absolute error: **`2.2 × 10⁻⁵`**)
  - Max stoichiometric mass-balance residual: **`1.42 × 10⁻¹⁴`**
- **Anaerobic perturbation (`EX_o2_e` lb = 0)**:
  - Growth drops from `0.873922` → **`0.211663 hr⁻¹`**; ethanol secretion rises to **`8.279455 mmol/gDW/h`**.
- **Exhaustive 137-gene single-knockout screen**:
  - **7 essential genes**: `gltA` (`B0720`), `icd` (`B1136`), `gapA` (`B1779`), `ptsH` (`B2415`), `ptsI` (`B2416`), `eno` (`B2779`), `pgk` (`B2926`).
  - **40 partial growth defects** (e.g. `B0114`/`B0115`: `0.9116`, `B0116`: `0.8952`, `B0721–B0724`: `0.9318`).
  - **90 neutral** under aerobic M9 glucose.
- **FVA (95% of optimum)**: Verified bounds across `PFK`, `PYK`, `PDH`, `CS`, `LDH_D`, `ATPM`, and `BIOMASS_Ecoli_core_w_GAM`.

---

## 2. Engine 01 — Ensembl GRCh38 Full-Length CDS & NCBI ClinVar
- **Full-length canonical CDS hotspot verification** (exact match on real GRCh38 sequences):
  - `KRAS` (`ENST00000311936`, 567 bp): `c.35G>A` → **`p.G12D`** (`Grantham = 93.77`, `missense_variant`) ✅
  - `TP53` (`ENST00000269305`, 1182 bp): `c.524G>A` → **`p.R175H`** (`Grantham = 28.82`, `missense_variant`) ✅
  - `BRAF` (`ENST00000646891`, 2301 bp): `c.1799T>A` → **`p.V600E`** (`Grantham = 121.33`, `missense_variant`) ✅
- **NCBI ClinVar benchmark** (125 retrieved; 80 usable unambiguous pathogenic/benign SNVs across `BRAF`, `BRCA1`, `KRAS`, `PTEN`, `TP53`; 13 pathogenic, 67 benign; **gene-grouped split**):
  - `VariantImpactClassifier`: **ROC-AUC = `0.8000`**, **Brier score = `0.1168`**
  - Grantham-only baseline: **ROC-AUC = `0.8000`**
  - *Caveat*: Evaluates ClinVar clinical significance labels, which are distinct from general biochemical functional impact.

---

## 3. Engine 02 — UniProtKB Swiss-Prot (80 Human Proteins) + STRING v12 (816 Edges, score ≥ 700)
- **Full-length canonical hotspot stability proxies**:
  - `KRAS` (`P01116`, 189 aa) `G12D`: `ddg_proxy = 2.954` (`strongly_perturbing`)
  - `TP53` (`P04637`, 393 aa) `R175H`: `ddg_proxy = 1.235` (`moderately_perturbing`)
  - `BRAF` (`P15056`, 766 aa) `V600E`: `ddg_proxy = 3.610` (`strongly_perturbing`)
- **Inductive vs Transductive PPI Link Prediction (Critical Diagnostic Finding)**:

| Split Protocol | Model | ROC-AUC | PR-AUC | Interpretation |
|---|---|---|---|---|
| **Transductive** (edge-disjoint, known graph topology) | `GraphSAGE` | **`0.7997`** | **`0.7318`** | Strongly recovers missing links using interactome structure |
| **Transductive** (edge-disjoint, known graph topology) | `GATPPI` | **`0.7858`** | **`0.7319`** | Strongly recovers missing links using attention |
| **Inductive** (3-seed strict node-disjoint, cold-start) | `GraphSAGE` | `0.2434 ± 0.0254` | `0.3592` | Unseen nodes lack neighbors + bulk AA features collapse |
| **Inductive** (3-seed strict node-disjoint, cold-start) | `GATPPI` | `0.3013 ± 0.0521` | `0.3865` | Unseen nodes lack neighbors + bulk AA features collapse |
| **Inductive** (raw features only) | Cosine Baseline | `0.4290 ± 0.0126` | `0.4733` | `test_pos` mean cos `0.9773` vs `test_neg` `0.9808` |

**Why inductive cold-start collapsed (verified quantitatively)**: Bulk biophysical AA composition gives near-identical cosine similarity (`0.9773` pos vs `0.9808` neg) across globular human signaling proteins, and unseen test proteins have zero training message-passing edges. Pretrained evolutionary embeddings (**ESM-2**) are therefore directly motivated for cold-start inductive PPI generalization, while **GraphSAGE/GAT already excel (`0.79–0.80` AUC)** at transductive interactome completion.

---

## 4. Not Yet Benchmarked on External Public Cohorts
- **Engine 04 (Multi-Omics)**: Real matched cohorts (e.g., TCGA BRCA, ROSMAP) require bulk file downloads beyond quick API samples.
- **Engine 05 (Spatial Tissue)**: Real 10x Visium datasets (e.g., DLPFC, BRCA) require larger `.h5ad` / SpaceRanger archives.
- **Ensembl TP53 Orthologs**: Returned 1 sequence via default `homology/id` flags; update query parameters (`aligned=0;sequence=cds`) for multi-species real phylogeny.
