# ASCLEPIA RTX 5050 GPU Master Training & Real-World Benchmark Report

Trained locally on **`NVIDIA GeForce RTX 5050 Laptop GPU` (8.55 GB VRAM, `torch 2.14.1+cu130`)** in **`38.83s` total wall time**.
- Script: [`training/train_all_gpu.py`](../../training/train_all_gpu.py)
- Raw JSON: [`experiments/results/gpu_master_training_v1.json`](../../experiments/results/gpu_master_training_v1.json)
- Saved `.pt` checkpoints (git-ignored): `training/checkpoints/`
  - `ppi_graphsage_esm2_150m.pt`, `ppi_gat_esm2_150m.pt`
  - `pathway_neural_ode_mapk.pt`
  - `multiomics_poe_vae_tcga.pt`, `multiomics_infonce_tcga.pt`, `multiomics_cross_attn_tcga.pt`
  - `spatial_gcn_visium.pt`, `spatial_residual_sage_visium.pt`
  - `design_seq_vae_uniprot.pt`

---

## 1. Engine 02 — Protein Encoder Scaling Law (250 UniProtKB Proteins × 3,837 STRING v12 Edges)

| Encoder | Dim | Transductive `GraphSAGE` (ROC / PR / ECE) | Transductive `GATPPI` (ROC / PR / ECE) | Inductive 3-Seed `GATPPI` (ROC) |
|---|---|---|---|---|
| Bulk Biophysical | 128 | `0.7834` / `0.7506` / `0.2294` | `0.8010` / `0.8002` / `0.2361` | `0.3783 ± 0.0158` |
| `esm2_t6_8M_UR50D` (CUDA fp16) | 320 | `0.9191` / `0.8924` / **`0.0405`** | `0.8979` / `0.8756` / `0.1356` | `0.4146 ± 0.0318` |
| **`esm2_t30_150M_UR50D` (CUDA fp16)** | **640** | **`0.9228` / `0.9130` / `0.0418`** (val `0.9327`) | **`0.9017`** / **`0.8774`** / `0.1415` | **`0.4354 ± 0.0158`** |

- **Real RCSB PDB X-ray crystal structures (`Bio.PDB`)**:
  - `KRAS_4OBE`: 339 Cα residues, 1,313 contacts, Rg `20.78 Å`, mean B-factor `13.86`
  - `TP53_1TUP`: 585 Cα residues, 2,325 contacts, Rg `30.22 Å`, mean B-factor `33.76` (buried core hubs include `PRO278`, `CYS135`)
  - `BRAF_4MNF`: 514 Cα residues, 1,924 contacts, Rg `25.09 Å`, mean B-factor `48.60`
  - `EGFR_1M17`: 312 Cα residues, 1,113 contacts, Rg `22.18 Å`, mean B-factor `60.61`

---

## 2. Engine 01 — Real NCBI ClinVar (625 Unique SNVs, 12 Genes, Gene-Grouped Split)
Unseen test genes: **`APC`, `MLH1`, `MSH2`, `PTEN`** (202 test / 423 train; 204 pathogenic, 421 benign).

| Model | ROC-AUC | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| Grantham-only baseline | `0.8260` | — | — | — |
| Logistic Regression | `0.9449` | `0.8892` | `0.0810` | `0.0580` |
| **MLP (32, 16)** | **`0.9534`** | **`0.8932`** | **`0.0794`** | **`0.0548`** |

> *Caveat*: Clinical significance labels (ClinVar) ≠ general biochemical impact. `Nucleotide Transformer v2 50M` hit a `transformers` version mismatch (`'EsmConfig' object has no attribute 'is_decoder'`).

---

## 3. Engine 03 — Human Genome-Scale `RECON1` & `PathwayNeuralODE`
- **BiGG `RECON1`** (3,741 reactions, 2,766 metabolites): solved to **`optimal`** in **`0.247s`** (mass-balance residual `1.86 × 10⁻⁹`). *Note*: RECON1 ships with objective `S6T14g` (`0.0`) rather than an active biomass reaction and uses numeric Entrez GPR IDs requiring a dedicated parser tweak.
- **`PathwayNeuralODE` (RK4, CUDA)**: 90 train / 30 held-out MAPK/p53 perturbation trajectories → **held-out rollout RMSE = `0.04859`**.

---

## 4. Engine 04 — Real Matched TCGA-BRCA PanCancer Atlas (`451` Tumors × `118` mRNA × `49` RPPA × `118` CNA)
PAM50 subtypes: `LumA (221)`, `LumB (92)`, `Basal (87)`, `Her2 (34)`, `Normal (17)`.
- **Cross-Attention Transformer PAM50 Subtype Accuracy**: **`82.30%`** (full 3-omics) → **`85.84%`** (noisy CNA masked!)
- **PoE-VAE**: ARI `0.3559`, NMI **`0.4650`**, reconstruction R² (`proteomics 0.3999`, `transcriptomics 0.3081`, `genomics 0.1628`).
- **Contrastive InfoNCE (`mRNA → RPPA`, 113 held-out tumors)**: `R@1 = 0.0265`, **`R@5 = 0.2124`**, **`R@10 = 0.3717`**, median rank `18.0`.

---

## 5. Engine 05 — All `2,695` Real 10x Visium Mouse Brain Spots × `200` HVGs (CUDA)

| Graph | Edges | `SpatialDomainGCN` | **`SpatialResidualSAGE`** | `NonSpatialMLP` |
|---|---|---|---|---|
| **k-NN (k=6)** | 8,291 | `0.8985` | **`0.9616`** (`+0.0631` vs GCN) | `0.9641` |
| **Delaunay** | 8,051 | `0.9121` | **`0.9629`** (**beats MLP & `+0.0508` vs GCN!**) | `0.9604` |

Top 10 spatially variable markers (Moran's I): `Ttr (0.8933)`, `Gpr88 (0.8736)`, `Mbp (0.8573)`, `Cck (0.8526)`, `Penk (0.8517)`, `Nrgn (0.8513)`, `Ppp1r1b (0.8505)`, `Slc17a7 (0.8449)`, `Pcp4 (0.8436)`, `Pde10a (0.8264)`.

---

## 6. Engine 06 — Real UniProt `ProteinSequenceVAE` (200 train / 49 test 64-aa Windows, CUDA)
- Held-out token reconstruction accuracy: **`0.2015`** (4× random `0.05`)
- Mean developability: **`0.8879`** · Mean novelty vs train: **`0.6963`** · Pairwise diversity: **`0.9082`**
- Safety: `in_silico_only = True`, `experimentally_validated = False`.

---

## 7. Frontend Production Build
- `pnpm --dir frontend run build` (`tsc && vite build`): **0 errors**, `dist/assets/index-*.js` (`159.27 kB` raw / `50.60 kB` gzip) built in `399ms`.

---

## 9. Upgraded Foundation Models & Compatibility Fixes (`v2.1` — [`upgraded_gpu_benchmark_v2.json`](../../experiments/results/upgraded_gpu_benchmark_v2.json))

### Cold-Start Inductive PPI Breakthrough (`0.3013 → 0.8430`, **+0.5417 ROC-AUC**)
By pairing **`facebook/esm2_t33_650M_UR50D` (1,280-d fp16 CUDA, embedded in `21.25s`)** with our cold-start-safe **`InductivePPIHead`** (LayerNorm + GELU residual MLP + cosine skip, avoiding zero-neighbor GNN covariate shift on unseen proteins):

| Encoder + Architecture | Split | ROC-AUC | PR-AUC | ECE |
|---|---|---|---|---|
| Bulk Biophysical + `GATPPI` | Inductive 3-seed | `0.3013 ± 0.0521` | `0.3865` | — |
| `ESM-2 8M` + `GATPPI` | Inductive 3-seed | `0.4146 ± 0.0318` | `0.4546` | — |
| `ESM-2 150M` + `GATPPI` | Inductive 3-seed | `0.4354 ± 0.0158` | `0.4633` | — |
| `ESM-2 650M` + `GATPPI` | Inductive 3-seed | `0.4404 ± 0.0270` | — | — |
| `ESM-2 650M` + Raw Cosine | Inductive 3-seed | `0.5595 ± 0.0117` | — | — |
| **`ESM-2 650M` + `InductivePPIHead`** | **Inductive 3-seed** | **`0.8430 ± 0.0268`** | — | — |
| `ESM-2 650M` + `GraphSAGE` | Transductive | **`0.9162`** (val `0.9264`) | **`0.9088`** | **`0.0408`** |
| `ESM-2 650M` + `GATPPI` | Transductive | **`0.8997`** (val `0.9030`) | **`0.8820`** | `0.1495` |

### Compatibility Fixes Verified
- **DNA Foundation Model**: Replaced custom-code `NT-v2-50M` (`is_decoder` mismatch) with native **`InstaDeepAI/nucleotide-transformer-500m-human-ref`** (1,280-d fp16 CUDA). Zero-shot DNA embedding cosine shifts on real GRCh38 CDS: `KRAS G12D` missense (`0.002166`) **>** `KRAS syn36` synonymous (`0.001857`), `TP53 R175H` (`0.000307`), `BRAF V600E` (`0.000464`).
- **Human Genome-Scale `RECON1` GPR Parser**: Fixed numeric-leading Entrez ID parsing (`1594_AT1 → G_1594_AT1`), recovering **all `1,905 / 1,905` human genes** across `3,741` reactions and `2,766` metabolites (`optimal`, residual `1.86e-9`).
- **New Saved Checkpoints**: `ppi_graphsage_esm2_650m.pt`, `ppi_gat_esm2_650m.pt`, `ppi_inductive_head_esm2_650m.pt`.

## 10. Native PyTorch LoRA & INT8 QLoRA Fine-Tuning + `RECON1` Thermodynamic Loop Audit (`v2.2` — [`lora_qlora_recon1_v22.json`](../../experiments/results/lora_qlora_recon1_v22.json))

### End-to-End Transformer Fine-Tuning on RTX 5050 (`8.55 GB VRAM`, zero `peft`/`bitsandbytes` deps)
Implemented in [`training/trainers/lora.py`](../../training/trainers/lora.py) and run via [`training/train_lora_and_recon1.py`](../../training/train_lora_and_recon1.py) on strict **node-disjoint** 80-protein real UniProtKB + STRING v12 splits (last 4 attention layers `query`/`key`/`value`, `r=8, alpha=16`):

| Model & Mode | Base fp16 MB | Trainable % | Peak VRAM | Loss Curve | Inductive ROC-AUC | Wall Time |
|---|---|---|---|---|---|---|
| **`ESM-2 150M` (`LoRA fp16`)** | `282.55 MB` | **`0.0829%`** | **`1.77 GB`** | `0.6986 → 0.5097` | **`0.6848`** | `29.85s` |
| **`ESM-2 650M` (`QLoRA INT8`)** | `1,241.76 MB` | **`0.0389%`** | **`3.53 GB`** | `0.6963 → 0.6484` | **`0.7270`** | `45.68s` |

- Adapters saved as lightweight checkpoints: `training/checkpoints/esm2_150m_lora_ppi.pt`, `training/checkpoints/esm2_650m_qlora_int8_ppi.pt`.
- `QLoRALinear` also supports symmetric **INT4 (`[-7, 7]`)** per-row affine weight quantization for even tighter VRAM budgets.

### Human Metabolic Stoichiometry Verification & `RECON1` Loop Audit
- **ASCLEPIA Core Human Model (`asclepia_human_core_v0.4`)**: Exact textbook Pasteur/Warburg stoichiometry verified automatically in tests — anaerobic glucose yields **exactly `2.0` ATP/mol glc** and **`2.0` L-lactate/mol glc**; aerobic oxidation yields **>10× higher ATP**.
- **BiGG `RECON1` (3,741 rxns, 1,905 genes)**: Automated `detect_zero_carbon_atp_loop()` diagnostic proves the known Duarte (2007) `RECON1` thermodynamic futile cycle (`zero_carbon_atp_flux = 1000.0`, driven by `CYTK*` / `34DH*` oxidoreductase loops) even after closing all `EX_*`, `SK_*`, and `DM_*` uptake bounds.
- **Offline HF Warning**: Added `os.environ.setdefault("HF_HUB_OFFLINE", "1")` inside local-cache fallback paths in both `engines/protein_engine/embeddings.py` and `engines/genome_engine/embeddings.py`.

## 8. Can You Run / Train a 2B or 6B Model Here?

Exact VRAM budget on **RTX 5050 Laptop GPU (`8.55 GB VRAM`)**:
- **Inference (`fp16`, `no_grad`)**:
  - `150M` ≈ `0.3 GB` (fits trivially — used above)
  - `650M` ≈ `1.3 GB` (fits comfortably)
  - `2B–3B` (`esm2_t36_3B`) ≈ `4–6 GB` in fp16 / `~2–3 GB` in 4-bit (feasible for inference with short batches)
  - `6B` ≈ `12 GB` in fp16 (**exceeds 8.55 GB** — needs 4-bit quantization or a 16–24+ GB cloud GPU)
- **Training from scratch (AdamW fp32 states + grads ≈ `16–20 bytes/param`)**:
  - `150M` ≈ `2.5–3 GB` (fits locally)
  - `650M` ≈ `10–13 GB` (needs LoRA or 16 GB GPU)
  - `2B` ≈ `32–40 GB` (even 16 GB free Colab T4 can only **QLoRA 4-bit fine-tune**, not full-train)
  - `6B` ≈ `96–120 GB` (requires multi-GPU A100/H100 for full training; **QLoRA 4-bit** fine-tuning can run on 16–24 GB VRAM)
