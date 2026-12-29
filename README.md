# ASCLEPIA

**Adaptive System for Cellular & Life-scale Engineering and Intelligent Analysis**

> **In-Silico Research Notice**: ASCLEPIA is a computational research framework. All model predictions, simulations, and generated candidates are *in silico* hypotheses — not experimentally validated molecules or clinical diagnoses.

---

## Architecture (3 Innovation Layers)

1. **Layer 1 — Biological Intelligence (Engines 01–06)**
   - **01 Genome & Evolution Engine** (`engines/genome_engine`): VCF/FASTA parsing, variant normalization, CDS/codon mutation annotation (`KRAS p.G12D`, `TP53 p.R175H`, `BRAF p.V600E`), k-mer/DNABERT-2 adapter embeddings, Shannon conservation, K2P/UPGMA phylogeny, group-split functional impact model.
   - **02 Protein Intelligence Engine** (`engines/protein_engine`): Sequence QC, cached biophysical/ESM-2 adapter embeddings, Bio.PDB contact analysis, leak-free node-disjoint GraphSAGE/GAT PPI evaluation, stability proxy.
   - **03 Cellular Simulation Engine** (`engines/cellular_engine`): Exact HiGHS LP Flux Balance Analysis & FVA on a redox-balanced core central carbon model, GPR boolean gene knockouts, single-cell normalization/PCA/Ridge GRN inference, Hill-kinetic MAPK/p53 ODE dynamics & sensitivity analysis.
   - **04 Multi-Omics Intelligence Engine** (`engines/multiomics_engine`): Strict matched-sample validation, modality-specific normalization, Product-of-Experts Multi-Modal VAE with modality dropout, contrastive InfoNCE cross-modal retrieval, unimodal & concat baselines.
   - **05 Spatial Tissue Modeling Engine** (`engines/tissue_engine`): k-NN/radius spatial graphs, Moran's I autocorrelation, permutation neighborhood enrichment, ligand-receptor communication scoring, SpatialDomainGCN vs NonSpatialMLP baseline.
   - **06 Biological Design Engine** (`engines/design_engine`): Motif-preserving evolutionary optimization, PyTorch Sequence VAE baseline, chemical liability/developability filters, novelty/diversity reporting, mandatory safety notices.
2. **Layer 2 — Cross-Scale Intelligence**
   - **Biological Knowledge Graph** (`knowledge_graph/`): Typed NetworkX graph (with Cypher export & optional Neo4j adapter).
   - **07 System Integration & Simulation Engine** (`engines/integration_engine`): Cross-scale propagation, Monte Carlo uncertainty bounds, provenance DAGs, and explicit `INSUFFICIENT_EVIDENCE` / `UNSUPPORTED` transition gates.
3. **Layer 3 — Autonomous Scientific Intelligence**
   - **LangGraph Agentic Orchestrator** (`agents/`): Deterministic `Planner → Data → Omics → Simulation → Analysis` workflow (runs fully offline without an LLM API key).
   - **FastAPI Backend** (`api/`) & **React + TypeScript Research Console** (`frontend/`).

---

## Quickstart

```bash
# Install dependencies
pip install -r requirements.txt
pip install --no-deps -e .

# Run full test suite (unit, integration, end-to-end Scenarios A-E)
python -m pytest

# Run reproducible benchmarks & cross-scale ablation
python experiments/benchmarks/run_all_benchmarks.py

# Start FastAPI server (OpenAPI docs at http://localhost:8000/docs)
uvicorn api.server:app --reload --port 8000

# Start React Research Console (http://localhost:5173)
cd frontend && npm install && npm run dev
```

---

## API Endpoints

| Endpoint | Description |
|---|---|
| `GET /api/health` | Service status, engine count, KG summary |
| `POST /api/genome/analyze` | Variant annotation, VCF parsing, conservation, phylogeny |
| `POST /api/protein/analyze` | QC, embeddings, node-disjoint PPI GNN, mutation stability proxy, PDB |
| `POST /api/cellular/simulate` | FBA, FVA, GPR knockouts, GRN inference, ODE dynamics |
| `POST /api/omics/integrate` | Multi-omics PoE-VAE, contrastive retrieval, baselines |
| `POST /api/tissue/analyze` | Spatial GCN vs MLP, Moran's I, niche enrichment, LR pairs |
| `POST /api/design/evaluate` | In-silico candidate generation & developability ranking |
| `POST /api/simulation/run` | Cross-scale mutation-to-phenotype & drug simulation |
| `POST /api/agents/query` | Deterministic LangGraph multi-agent research query |
| `GET /api/kg/subgraph` | Knowledge Graph subgraph extraction |
| `GET /api/registry/models` | Registered model cards |
| `GET /api/registry/datasets` | Registered dataset catalog & checksums |
| `POST /api/jobs/simulation` | Async background simulation job submission |

---

## Documentation
- [PRD](docs/PRD.md) · [SRS](docs/SRS.md) · [Quickstart](docs/user_guides/quickstart.md)
- [Model Cards](docs/models/model_cards.md) · [Dataset Catalog](docs/datasets/dataset_catalog.md)
- [Benchmark Report](docs/benchmarks/benchmark_report.md) · [Changelog](docs/releases/CHANGELOG.md)
- [Research Paper Outline](docs/research/paper_outline.md) · [IP & Patent Notes](docs/research/ip_and_patent_notes.md)
- [System Architecture](architecture/system_architecture.md) · [Engine Architecture](architecture/engine_architecture.md) · [Agent Architecture](architecture/agent_architecture.md)

## License
Apache License 2.0 — see [LICENSE](LICENSE).

---

## `v3.1.0-science` Verified Results Snapshot
All results below are strictly **`in_silico_only=True`, `experimentally_validated=False`**. Earlier unmatched PPI score `0.8430` and synthetic cross-scale `R²=0.7777` are explicitly archived as historical/demo references.

| Engine / Upgrade | Scope | Verified Metric | Report |
|---|---|---|---|
| **Protein (PPI-2 + Calibration)** | 1,000 reviewed Swiss-Prot proteins, 3-seed degree-matched | `ESM-2 650M` `InductivePPIHead`: ROC-AUC **`0.8020`** (node-disjoint), **`0.8130`** (cluster-disjoint), **`0.8069`** (physical `escore ≥ 0.4`). Temperature scaling cut ECE **`0.2258 → 0.0705`** (`-0.1553`) & Brier `0.2449 → 0.1910`. | [wave2_report.md](research/benchmarks/ppi/wave2_report.md) · [v31/report.md](research/benchmarks/v31/report.md) |
| **Genome (VEP + ClinVar LOGO + LoRA)** | 205 exact GRCh38 CDS SNVs, 6 genes + live Ensembl VEP | `grantham_only` **`0.9306`** > `kmer_4` `0.8195` > raw `NT-500M` probe `0.6371` > `NT-500M` LoRA unseen genes (`PTEN`, `TP53`) `0.5516` (`1.15 GB` VRAM, overfits with 4 train genes). 6 canonical variants verified live via Ensembl VEP REST. | [wave2_report.md](research/benchmarks/genome/wave2_report.md) · [v31/report.md](research/benchmarks/v31/report.md) |
| **Cellular (`iAB_RBC_283`)** | Curated human RBC model (`469` rxns) + `e_coli_core` | `iAB_RBC_283` zero-carbon ATP loop **`False`** (`-0.0`), anaerobic glycolysis **`2.0` ATP/Glc**. `e_coli_core` WT `0.873922 hr⁻¹`. | [wave3_report.md](research/benchmarks/cellular/wave3_report.md) |
| **Multi-Omics (`BRCA → LUAD`)** | Real matched cohorts (`0` patient overlap) | InfoNCE `mRNA → RPPA` R@5: **`0.3947`** (`9.0×` random) held-out BRCA; **`0.0945`** (`5.8×` random) zero-shot LUAD. | [wave3_report.md](research/benchmarks/multiomics/wave3_report.md) |
| **Spatial (10x Visium)** | 2,695 mouse brain spots, buffered block holdout | `ResSAGE=0.9826` = `MLP=0.9826` > `GAT=0.9677` > `GCN=0.9652` (PCA+KMeans transcriptional niches). | [wave3_report.md](research/benchmarks/spatial/wave3_report.md) |
| **Real Cross-Scale Fusion** | Real TCGA-BRCA RPPA (`n=458`, 49 proteins, 3 seeds) | CNA `0.0563` · Naive concat `0.1517` · **Gated CV fusion `0.1720`** · mRNA `0.1734`. | [v31/report.md](research/benchmarks/v31/report.md) |
| **Full-Scale Knowledge Graph** | UniProt + STRING v12 + Ensembl + BiGG `iAB_RBC_283` | **`2,326` nodes / `3,535` provenance-tagged edges** with contradiction detection. | [v31/report.md](research/benchmarks/v31/report.md) |
| **Google Colab T4 Scale-Up** | Turnkey 16 GB VRAM notebook for `PPI-3`/`PPI-4` | [notebooks/asclepia_colab_t4_scale.ipynb](notebooks/asclepia_colab_t4_scale.ipynb) | — |

### `v3.2.0-ppi3` — Colab T4 Scale-Up (`5,000` Reviewed Human Proteins, `~24.5%` Proteome)
| Dataset / Split | `InductivePPIHead` ROC-AUC | PR-AUC | Calibrated ECE | `GATPPI` | `Cosine` | Report |
|---|---:|---:|---:|---:|---:|---|
| PPI-3 `node_disjoint` (`26,350` functional edges) | **`0.8657 ± 0.0043`** | `0.8681` | **`0.0420`** | `0.6928` | `0.5800` | [ppi3_report.md](research/benchmarks/ppi/ppi3_report.md) |
| PPI-3 `cluster_disjoint` (`4,721` homology clusters) | **`0.8662 ± 0.0029`** | `0.8661` | **`0.0423`** | `0.6982` | `0.5791` | [ppi3_report.md](research/benchmarks/ppi/ppi3_report.md) |
| PPI-3 **Physical** (`escore ≥ 0.4`, `13,638` edges) | **`0.8622 ± 0.0071`** | — | **`0.0499`** | — | — | [ppi3_report.md](research/benchmarks/ppi/ppi3_report.md) |

### `v3.3.0-ppi4` — Full Human Proteome (`19,243` Reviewed Swiss-Prot Proteins, `94.3%` Coverage)
Vectorized strict endpoint-matched + training-degree-matched negatives, 3 seeds `[42, 7, 123]`, inner-val temperature scaling (`in_silico_only=True`, `experimentally_validated=False`):

| Stage / Split | Proteins | Edges | `InductivePPIHead` ROC-AUC | PR-AUC | **Calibrated ECE** | `Cosine` | Report |
|---|---:|---:|---:|---:|---:|---:|---|
| PPI-1 (`node_disjoint`) | 250 | 3,837 | `0.7774 ± 0.0237` | `0.7674` | `0.1725` *(raw)* | `0.5507` | [remediated_report_v3.md](research/benchmarks/ppi/remediated_report_v3.md) |
| PPI-2 (`node_disjoint`) | 1,000 | 2,141 | `0.8020 ± 0.0060` | `0.8064` | `0.0705` | `0.6046` | [wave2_report.md](research/benchmarks/ppi/wave2_report.md) |
| PPI-3 (`cluster_disjoint`) | 5,000 | 26,350 | `0.8662 ± 0.0029` | `0.8661` | `0.0423` | `0.5791` | [ppi3_report.md](research/benchmarks/ppi/ppi3_report.md) |
| **PPI-4 (`node_disjoint`)** | **19,243** | **197,480** | **`0.9223 ± 0.0013`** | **`0.9303`** | **`0.0382`** | `0.5948` | [ppi4_report.md](research/benchmarks/ppi/ppi4_report.md) |
| **PPI-4 (`cluster_disjoint`, 16,258 clusters)** | **19,243** | **197,480** | **`0.9168 ± 0.0043`** | **`0.9247`** | **`0.0376`** | `0.5969` | [ppi4_report.md](research/benchmarks/ppi/ppi4_report.md) |
| **PPI-4 Physical (`escore ≥ 0.4`)** | **19,243** | **76,169** | **`0.9371 ± 0.0011`** | **`0.9464`** | **`0.0464`** | — | [ppi4_report.md](research/benchmarks/ppi/ppi4_report.md) |

### `v3.4.0-maxroi` — `ESM-2 3B vs 650M`, External `BioPlex 3.0`, End-to-End LoRA, 60-Gene ClinVar & `ESMFold`
| Experiment | Key Verified Result | Report |
|---|---|---|
| **`ESM-2 3B` vs `650M`** (`2,998` exact shared proteins) | `node_disjoint`: `0.8623 → 0.8641` (`+0.0018`); `cluster_disjoint`: `0.8622 → 0.8629` (`+0.0007`); `physical`: `0.8510 → 0.8503` (`-0.0007`) — frozen backbone plateaus! | [max_roi_report.md](research/benchmarks/v34/max_roi_report.md) |
| **External `BioPlex 3.0` AP-MS** (`104,525` pairs, zero-shot) | All BioPlex: **`0.6301`** (cos `0.5335`); **Novel non-STRING (`89,642` pairs)**: **`0.5943`** (cos `0.5203`) — exposes real cross-assay shift vs STRING! | [max_roi_report.md](research/benchmarks/v34/max_roi_report.md) |
| **End-to-End `ESM-2 650M` LoRA** (unseen–unseen) | ROC-AUC **`0.7233`**, PR-AUC **`0.7210`**, `2.98 GB` VRAM, `0` fallbacks. | [max_roi_report.md](research/benchmarks/v34/max_roi_report.md) |
| **ClinVar GRCh38 (`60` genes, `9,052` ≥1-star SNVs)** | 5-fold gene-disjoint GroupKFold: ROC-AUC **`0.8900`** (`0.8842–0.8958`), PR-AUC **`0.8884`**, ECE **`0.0155`**. | [max_roi_report.md](research/benchmarks/v34/max_roi_report.md) |
| **`ESMFold` 3D pLDDT (Engine 06)** | `design_4=73.38`, `design_1=73.31`, `wt_kras_60=73.21` vs `random_ctrl=42.18` (**`+31.2` pLDDT**). | [max_roi_report.md](research/benchmarks/v34/max_roi_report.md) |

### `v3.5.0-complete` — All 14 Audit Phases (`P0`–`P13`) Verified
- **Phase 2 — Published PPI Baselines (`PPI-3`, 5,000 proteins, 3 seeds, degree-matched)**: **`InductivePPIHead` `0.8710 ± 0.0049`** > `Topsy-Turvy-style` `0.8626` > `DPPI-style` `0.8611` > `D-SCRIPT-style` `0.8441` > `PIPR-style` `0.8408` > `Cosine` `0.5766` (all 4 network-only heuristics = **`0.5000`**, proving zero leakage).
- **Phase 2 — `BioPlex 3.0` Cross-Cell-Line & Multi-Assay (`293T → HCT116`, `42,055` novel pairs)**: `STRING-only` `0.5936` → **`BioPlex 293T-only` `0.6952` (`+0.1016`!)** → `Multi-assay` `0.7550` all / `0.6875` novel ([phase2_report.md](research/benchmarks/ppi/phase2_report.md)).
- **Phase 3 — Remediated ClinVar (`9,052` ≥1-star, 60 genes, explicit missingness, nested cal.)**: `full = 0.8900` (`1-star = 0.8658`, `2-star = 0.8909`), hard **missense-only = `0.6579`**, `vep_annotate` wired into `GenomeEvolutionEngine` ([phase3_report.md](research/benchmarks/genome/phase3_report.md)).
- **Phases 4–6**: `iAB_RBC_283` media presets + Neural-ODE future extrap RMSE `0.02071`; TCGA matched vs shuffled Pearson `r` **`0.3217` vs `-0.0005`**; Visium BH-FDR `15/15` HVGs `q ≤ 0.05`.
- **Phase 9 — Real Cross-Scale Integration Breakthrough (`TCGA-BRCA` RPPA, `n=458`, 49 proteins, 3 seeds)**: **`elasticnet_concat` `0.1973`** beats best single scale **`mrna_only` `0.1734`** (**`+0.0239` positive real-data integration gain!**) and `naive_concat_ridge` `0.1517` (**`+0.0456`**) ([phase9_report.md](research/benchmarks/integration/phase9_report.md)).
- **Phases 7, 8, 10–13**: `ESMFoldEvaluator` adapter (cache-first, zero fabrication), `ASCLEPIA_KG_MODE=full` (`2,326` nodes / `3,535` edges), `SQLiteJobStore` durable API jobs + cancel, 12-query agent eval, Protein UI cross-assay summary, and experimental gated `engines/organism_engine/` (Bergman minimal glucose–insulin–cytokine ODE).

### `v3.6.0-perfected` — Deep Science Verification, Paired Stats & Full Multi-Assay KG
- **Cross-cohort real integration gain (`TCGA-BRCA` & `TCGA-LUAD`)**: `elasticnet_concat` beat best single scale (`mrna_only`) in **both** cohorts (`+0.0239` BRCA: `0.1973` vs `0.1734`; `+0.0059` LUAD: `0.1477` vs `0.1418`), whereas naive concatenation degraded both.
- **Paired bootstrap significance (`PPI-3`, `5,000` proteins)**: `InductivePPIHead` significantly outperformed `Topsy-Turvy-style` (`Δ=+0.0093`, `95% CI [+0.0060, +0.0125]`, `p=0.0000`), achieving **`MRR=0.9154` / `Hit@10=0.9985`**.
- **Hard missense-only ClinVar (`n=2,602`, 60 genes)**: Adding biophysical deltas (`Δhydro, Δcharge, Δmass, P/G`) lifted `0.6578 → 0.7030` (**`+0.0452`**); protein-mean `ESM-2 PCA-16` = `0.7000`.
- **Full multi-assay KG `v2.0.0`**: **`19,555` nodes / `100,394` edges**, `107` multi-source discrepancies flagged ([report.md](research/benchmarks/v36/report.md), [manuscript_draft.md](research/publications/manuscript_draft.md)).

### `v3.7.0-validated` — Clean-Commit Scientific Validation & Reproducibility Closure (`git_dirty=False`)
Executed strictly from clean committed revision `7256cba` (`run_grade=release_clean`; [report.md](research/benchmarks/v37/report.md), [manuscript_draft.md](research/publications/manuscript_draft.md)):
- **P0 — Reproducibility**: `scripts/setup_data.py --verify` fails non-zero on missing files; `core/experiment/schema.py` enforces `require_clean=True`; CI installs pinned `requirements.lock` + frozen pnpm lockfile.
- **P1 — `PPI-3` 3-Seed Paired Cluster Bootstrap (`B=5,000`, Holm–Bonferroni) & Query-Level Ranking**: `InductivePPIHead` (`0.8739`) beats `Topsy-Turvy-style` (`+0.0064`), `DPPI-style` (`+0.0053`), `D-SCRIPT-style` (`+0.0269`), `PIPR-style` (`+0.0301`), and `Cosine` (`+0.2972`), all `p_holm=0.00200`. Remediated query-level ranking (`n=500`, fixed 100 negatives/query): **`MRR=0.5663`**, **`Hit@1=0.4420`**, **`Hit@10=0.8000`**.
- **P2 — True Zero-Shot Bidirectional Transfer (`TCGA-BRCA ↔ TCGA-LUAD`, no target retraining)**: `BRCA → LUAD`: `mrna_only=0.0655` → **`elasticnet_concat=0.1214`**; `LUAD → BRCA`: `mrna_only=0.0472` → **`elasticnet_concat=0.0887`**.
- **P3 — Multi-Assay KG `v2.1.0`**: **`19,555` nodes / `367,012` edges** (`STRING` + `BioPlex 293T` + `BioPlex HCT116`, real `pInt`/`pW` probabilities), **`28,675` multi-source pairs resolved** with immutable `evidence_history`.
- **P4 — Residue-Specific `ESM-2 650M` Masked-Marginal LLR (`n=600` exact UniProt missense, `22` genes)**: Zero-shot LLR **`0.9152`** ROC-AUC (vs Grantham `0.6682`, biophysical `0.6952`; calibrated 5-fold gene-disjoint combined = **`0.9050`**, ECE **`0.0287`**).
- **P5 — Honest Bergman Minimal ODE Validation (`clinical_use_permitted=False`)**: Healthy fit RMSE `20.15 mg/dL`; held-out IGT validation RMSE `51.55 mg/dL` (vs simple exp baseline `49.48 mg/dL`); Jacobian condition number `2885.1`.
- **P6 & P7**: Cooperative job cancellation + restart recovery + retry API, OpenAI-compatible `ConfigurableLLMPlanner` with offline fallback, refreshed `data/registry/models.json` (demoting fixture/synthetic models), and auto-generated manuscript synced strictly from canonical JSON manifests.

### `v3.8.0-production` — Engine Wiring, Full `release_clean` Benchmarks & Local End-to-End LoRA (`git_dirty=False`)
Executed cleanly from committed revisions `af98b6c` & `fbe5664` (`run_grade=release_clean`; [report.md](research/benchmarks/v38/report.md), [esm2_650m_lora_v38.json](research/results/manifests/esm2_650m_lora_v38.json)):
- **Production Engine Wiring + Fast KG Snapshot**: `GenomeEvolutionEngine` (`score_missense_llr`), `ProteinIntelligenceEngine` (`predict_ppi_calibrated`), `IntegrationEngine` (`elasticnet_fusion`), `4-state` oral-absorption OGTT ODE, offline `tests/conftest.py`, and **`9.21 MB` gzip KG `v2.1.0` snapshot** (`19,555` nodes / `367,012` edges).
- **Full Exact UniProt ClinVar LLR (`n=817`, `22` genes)**: Raw zero-shot **`0.9095`** (`ECE=0.1344`) → Platt-calibrated 5-fold gene-disjoint **`0.9077`** (**`ECE=0.0380`**); `512-AA` window **`0.9237`** vs `251-AA` `0.9172` (`n=400`).
- **Local `release_clean` `ESM-2 650M` End-to-End fp16 LoRA**: `600` steps, `824,833 / 651,865,494` trainable, `2.20 GB` VRAM, `0` fallbacks, **`ROC=0.6950`**, **`PR=0.6812`** (checkpoint SHA-256 `07e641d9786b...`).
- **Clean-Commit `PPI-4` (`19,243` proteins, 3 seeds) & Saved Checkpoint**: `node_disjoint=0.9215±0.0012`, `cluster_disjoint=0.9152±0.0046`, `physical=0.9342±0.0021` (`T=1.0738`, SHA-256 `f79af4a8e9a4...`).
- **Strict Pairwise `BioPlex 3.0` + Cold-Start Unseen Proteins**: `cold_start_both_unseen` (`293T=0.6238`, `HCT116=0.6435`) matches `all_mapped` (`0.6235` / `0.6400`), proving the external drop is **assay shift**, not seen-protein memorization.
- **Full-Length Crystal PDB Audit, `e_coli_core` Essentiality & 4-State OGTT ODE**: `KRAS_4OBE` (`339` res), `TP53_1TUP` (`585`), `BRAF_4MNF` (`514`), `EGFR_1M17` (`312`); `e_coli_core` M9 essentiality (`n=50`): **`Acc=0.9200`**, **`MCC=0.7597`**, **`ROC-AUC=0.9347`**; 4-state gut-absorption ODE cuts Healthy OGTT RMSE `20.15 → 4.87 mg/dL` (IGT `48.21`, T2D `108.07` — `clinical_use_permitted=False`).
- **React Console Build**: `pnpm run build` passed in `1.09s` with `0` errors.

### `v3.9.0` — Runtime & Release Integrity Closure
- **Lazy/optional `torch_geometric`**: Unrelated engines import cleanly even if PyG / `torch.jit.script` is incompatible; split **`requirements-cpu.lock`** (Linux Python 3.12 CI) and **`requirements-cuda.lock`**, plus an import-only smoke test for `torch` + all 7 engines in `.github/workflows/ci.yml`.
- **Strict Registry-Backed PPI Checkpoint Loading**: `CalibratedPPIPredictor` resolves `ppi_inductive_head_esm2_650m_ppi4` directly from `ModelRegistry`, verifies `checkpoint_sha256` at load time, loads weights with `strict=True`, and prefers safe `.safetensors` siblings (`scripts/export_safetensors.py`).
- **Safe Non-Pickle KG Snapshot & Categorized Setup**: Replaced gzip pickle with safe JSONL.gz tables (`nodes.jsonl.gz` + `edges.jsonl.gz` + `manifest.json`) and added `--readiness-report` (`required` / `optional` / `external`).
- **4-State OGTT Route**: Wired `organism_ogtt` in `IntegrationEngine` and `POST /api/simulation/ogtt` returning `ogtt_four_state_gut_absorption_ode_v0.2` (`clinical_use_permitted=False`).
- **Release Consistency Gate**: Regenerated `manuscript_draft.md` promoting `v3.9.0`/`v3.8.0` canonical results to title/header/abstract and added `scripts/check_release_consistency.py` to CI.

### `v3.10.0` — Biological Transition Framework, KG `v3.0` Queries & Flagship 1 (`Variant → Cell`)
- **Formal `BiologicalTransition` Contract (`core/schemas/transitions.py`)**: Enforces typed statuses (`SUPPORTED`, `SUPPORTED_WITH_ASSUMPTIONS`, `INSUFFICIENT_EVIDENCE`, `UNAVAILABLE`, `REJECTED`) and `CausalEvidenceTier`; **forbids numeric effects on non-supported transitions**.
- **KG `v3.0` Assay Separation (`knowledge_graph/graph.py`)**: Added `query_physical_interactions()` vs `query_functional_associations()` and `validate_evidence_records()` so STRING functional associations never masquerade as direct physical interactions.
- **Flagship 1 Pipeline (`pipelines/flagship_variant_to_cell.py` + `POST /api/simulation/flagship/variant-to-cell`)**: Executes `KRAS p.G12D` across genome → transcript → protein → sequence/LLR → crystal PDB (`KRAS_4OBE`) → assay-stratified KG → MAPK ODE, then honestly stops at `cell_to_tissue=INSUFFICIENT_EVIDENCE` and `tissue_to_organism=UNAVAILABLE`.

### `v4.0.0` — Multi-Scale Biological Intelligence Platform
- **Engine 2.0 Extensions**:
  - `AssayAwarePPICalibrator` (`engines/protein_engine/assay_aware.py`) separating STRING vs BioPlex AP-MS observation calibration.
  - Extended mechanistic ODE templates (`PI3K-AKT`, `p53-MDM2-p21`, `G1/S` cell cycle) in `engines/cellular_engine/pathways_v4.py` + `bigg_RECON1.json` dimension audit.
  - Generalized LOMO multi-modal fusion + cross-modal disagreement (`engines/multiomics_engine/fusion_v4.py`).
  - Multi-objective Design Evaluator preserving individual sequence/biophysical/novelty/aggregation/ESMFold metrics (`engines/design_engine/evaluators_v4.py`).
  - 5-state hepatic EGP + beta-cell OGTT ODE (`simulate_ogtt_five_state_hepatic`).
- **Three Flagship Demonstrations (`scripts/run_v40_flagships.py`)**: `Flagship 1` (`KRAS p.G12D` variant→cell), `Flagship 2` (`TCGA-BRCA` / `TCGA-LUAD` multi-omics TME LOMO ablation), and `Flagship 3` (3- vs 4- vs 5-state OGTT ODE).
- **Scientific Critic & Governance (`agents/critic.py`)**: `HypothesisRecord` + deterministic `ScientificCriticAgent` enforcing no fabricated numbers on unsupported transitions, no clinical-use claims, and provenance checks.
- **Interactive Cross-Scale DAG UI & Docker**: Added `frontend/src/components/CrossScaleDAG.tsx` wired to Flagship 1, plus `Dockerfile` / `docker-compose.yml` (CPU & GPU profiles).

### `v4.1.0` — Operational Wiring, `release_clean` Flagships & Deeper Science Closure
- **Full API Wiring + Critic + Hypothesis Memory**: Added `POST /api/simulation/flagship/tme`, `/api/simulation/ogtt/v5`, `/api/cellular/pathway`, `/api/design/multi-objective`, `/api/critic/audit`, and SQLite-backed `GET/POST /api/hypotheses` (`core/memory/hypothesis_store.py`). `ScientificCriticAgent` now runs automatically inside `AsclepiaOrchestrator.run_query()`.
- **Exact `0.00`-Gap Degree-Matched `BioPlex 3.0` + Assay-Aware Calibration (`v41_deep_science_suite.json`, `git_dirty=False`)**: `293T` (`94.0/94.0`, `ROC=0.6207`), `HCT116` (`97.9/97.9`, `ROC=0.6384`), all hub tertiles `0.60–0.66`. **Fitting `AssayAwarePPICalibrator` on `293T` cut `HCT116` ECE `0.2598 → 0.0292` (nearly 9×)** and Brier `0.3097 → 0.2325`!
- **ClinVar Coordinate Discovery**: `isoform_mismatch_genes = 0` — **100% (`821/821`)** of missense SNVs in the `22` UniProt-present genes match exact canonical WT amino acids; the remaining `1,781` are simply `38` genes absent from `uniprot_human_ppi4.json`.
- **Full Human `RECON1` Sparse LP FBA (`3,741` rxns, `2,766` mets, `1,905` genes)** (`max_resid=5.66e-09`, `16` KOs in `1.6s`) & **5-state OGTT ODE LOO CV** (`healthy=2.89`, `igt=18.77`, `t2d=54.91 mg/dL`).
- **`v40_flagship_suite.json`** re-stamped **`run_grade=release_clean` (`git_dirty=False`)**.

### `v4.1.1` — Scientific Foundation Remediation (`release_clean`, `git_dirty=False`)
- **`RECON1` Free-ATP Loop Discovery (`v411_scientific_remediation.json`)**: Replacing BiGG's default `S6T14g` objective with `ATPM` (`atp_c+h2o_c→adp_c+h_c+pi_c`) under closed `EX_*` carbon exchanges revealed an **unconstrained `DM_`/`SK_` / internal free-ATP cycle (`zero_carbon_atp_loop_flux=1000.0`, `loop_free=False`)** — contrasting sharply with loop-free `iAB_RBC_283` (`0.0` zero-C, exact `2.0` ATP/Glc). Explicitly flagged so `RECON1` ATP fluxes are never misrepresented as stoichiometric yields.
- **Strict Unique, Collision-Free, Zero-Pair-Overlap `BioPlex 3.0` Calibration (`dups=0, cols=0`)**:
  - `293T` held-out (`n=10,000`): **ECE `0.2661 → 0.0360`** (`deg_gap=0.88`).
  - `HCT116`-only (`0` pair overlap w/ `293T`): **ECE `0.3042 → 0.0294`** (over `10×` drop!), **`ROC=0.5857`** (`deg_gap=1.07`) — transparently separating disjoint novel-pair generalization from overlapping-pair performance.
- **OGTT Claims Re-Scoped**: Explicitly separates calibration fit (`4-state` Healthy `4.87`), regime-specific expressiveness (`5-state` `1.09 / 14.85 / 43.01`), within-regime LOO interpolation (`2.89 / 18.77 / 54.91`), and unvalidated clinical subject-level generalization.

### `v4.2.0` — Application Foundation & Unified Research Workspace
- **Relational Application Store (`core/platform/store.py`)**: SQLite-backed (PostgreSQL-ready) schema for **PBKDF2-SHA256 salted auth & bearer sessions**, **owner-isolated Projects CRUD**, **Experiments**, and **immutable content-addressed Artifacts** with runtime SHA-256 verification.
- **Platform & Research API (`/api/v1/*`, `api/routes/platform_routes.py`)**: Auth (`register/login/me`), Projects, Experiments, Artifacts, **Research Plan Preview (`POST /api/v1/research/plan`)**, and **Approval-Gated Execution (`POST /api/v1/research/execute`)** running real engines + `ScientificCriticAgent` + persisting Experiment, Artifact & Hypothesis records.
- **Unified Research Workspace UI (`frontend/src/components/ResearchWorkspace.tsx`)**: Project Explorer, natural-language research question input, plan preview with explicit approval checkbox, interactive `CrossScaleDAG`, `ScientificCriticAgent` findings badge, project experiment history, and one-click JSON report export.

### `v4.3.0` — Scientific Intelligence Layer & `RECON1` Loop Root-Cause
- **Literature Intelligence (`agents/literature.py` + `POST /api/v1/literature/search`)**: Unified OpenAlex / Europe PMC / PubMed client with zero fabrication offline (`status="offline_network_disabled"`).
- **Experiment Designer (`agents/experiment_designer.py` + `POST /api/v1/experiments/design`)**: Normal-approx power/sample-size calculator + task-specific baselines, ablations, negative controls & reproducibility config.
- **Scientific Memory (`core/memory/scientific_memory.py` + `/api/v1/memory/*`)**: SQLite episodic/semantic claim store with automatic entity-level contradiction detection.
- **`RECON1` Loop Root-Cause Confirmed**: Even after closing **all** `EX_*`, `DM_*`, and `SK_*` exchanges, raw BiGG `RECON1` generates `1000.0` free ATP via internal reversible futile cycles (`CYTK1n/2/3/4/14n`, `2HCO3_NAt`, `34DHALDD` hitting `±999,999`) — confirming thermodynamic loopless FBA or curated `Human-GEM`/`iAB_RBC_283` is required for ATP yield claims.

### `v4.4.0` — Full `60`-Gene ClinVar `ESM-2 650M` LLR, `dFBA`, `BiologicalState` & UI Workspaces
- **Full `60/60`-Gene ClinVar Missense `ESM-2 650M` LLR (`v44_clinvar_60gene_full_llr.json`, `release_clean`, `git_dirty=False`):**
  - Fetched all `38/38` missing reviewed human UniProt sequences → **`n=2,467` exact WT-verified missense SNVs across all `60` genes** (`126` coordinate mismatches safely skipped).
  - **Zero-shot raw LLR: `0.9013`** (vs `Grantham=0.6664`, `Biophys=0.7031`; **`+0.2349` over Grantham!**)
  - **5-fold gene-disjoint Platt-calibrated LLR: `0.8976`**, **ECE `0.1846 → 0.0247` (`7.5×` better calibration!)**
- **Dynamic FBA (`engines/cellular_engine/dfba.py`) & Unified `BiologicalEntity`/`BiologicalState` (`core/schemas/biological_state.py`)**.
- **UI Workspaces (`DesignStudio.tsx` Pareto table & `ReproducibilityDashboard.tsx`)** compiled cleanly (`pnpm run build`: `1.00s`, `0` errors).

### `v4.5.0` — Hybrid Compute Scheduler & Reproducible Report Exporter
- **Hybrid Compute Scheduler (`core/execution/scheduler.py` + `GET /api/v1/compute/status`)**: Auto-detects CPU / CUDA VRAM / optional `ASCLEPIA_CLOUD_GPU_URL` and routes tasks cleanly between `local_cpu`, `local_gpu`, and `cloud_gpu`.
- **Report Exporter (`core/reports/exporter.py` + `GET /api/v1/experiments/{id}/report?fmt=html|md|json`)**: Generates self-contained dark scientific HTML, Markdown, and JSON experiment reports embedding SHA-256 provenance, `ScientificCriticAgent` audit badge, and `in_silico_only` safety footer.

### `v5.0.0` — Complete Multi-Scale Biological Research Application
- **3D Crystal PDB Viewer (`ProteinStructureViewer.tsx` + `GET /api/v1/protein/structure/{gene}`)**: Offline-safe interactive HTML5 Canvas rotatable/zoomable 3D Cα backbone viewer serving real cached RCSB structures (`KRAS_4OBE`, `TP53_1TUP`, `BRAF_4MNF`, `EGFR_1M17`), B-factor coloring, and residue highlighting.
- **Auth UI (`AuthModal.tsx` + Bearer token in `api.ts`)**: Sign-up / Login / Sign-out modal preserving anonymous `local_researcher` dev mode.
- **Scientific Intelligence Hub (`IntelligencePanel.tsx`)**: Dedicated UI combining **Literature Reader**, **Experiment Designer**, and **Scientific Memory & Contradiction Viewer**.
- **Chained Orchestrator & Assay-Aware PPI Runtime**: `AsclepiaOrchestrator.run_query()` now automatically returns `experiment_design`, offline-safe `literature`, and `critic_audit`; `CalibratedPPIPredictor.predict_pair(..., assay=...)` supports optional assay-aware calibration.
- **Multi-Service Production Blueprint (`docker-compose.prod.yml`)**: `postgres:16-alpine` + `redis:7-alpine` + `asclepia-api`.
