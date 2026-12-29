# ASCLEPIA `v3.8.0-production` Release-Clean Report (Auto-Generated)
- **Git Commit:** `af98b6cdabd36b1c8230dce1842df9d5b0983cf3` (`git_dirty=False`, `run_grade=release_clean`)
- **Script SHA-256:** `e137da13b89ff9b72518d688acae36dbb0d17a531c8b29efdc0566c09d28ea4e`
- **Policy:** Strictly `in_silico_only=True`, `experimentally_validated=False`, `clinical_use_permitted=False`.

## Track 2 — Full ClinVar Missense `ESM-2 650M` LLR (`n=817`, `22` Genes)
- Zero-shot raw LLR: ROC **`0.9095`** (PR `0.9682`, raw ECE `0.1344`)
- 5-fold gene-disjoint Platt-calibrated LLR: ROC **`0.9077`** (**ECE `0.0380`**)
- Grantham `0.6857` | Biophys `0.7123` | Combined `0.9051`
- Window ablation (`n=400`): `251-AA=0.9172` vs `512-AA=0.9237` (`Δ=+0.0065`)

## Track 4B — Clean-Commit `PPI-4` (`19,243` Proteins, 3 Seeds)
- `node_disjoint`: **`0.9215 ± 0.0012`** (ECE `0.0335`)
- `cluster_disjoint`: **`0.9152 ± 0.0046`** (ECE `0.0396`)
- `physical_escore>=0.4`: **`0.9342 ± 0.0021`** (ECE `0.0435`)
- Saved checkpoint: `training/checkpoints/ppi_inductive_head_esm2_650m_ppi4.pt` (`f79af4a8e9a41709...`, `T=1.0738`)

## Track 4A — Strict Pairwise `BioPlex 3.0` + TRUE Cold-Start Unseen-Protein Split
| Dataset | Subset | `n_pos` | `InductivePPIHead` ROC | Cosine ROC | Pos/Neg Mean Pair Deg |
|---|---|---:|---:|---:|---|
| `bioplex_293t` | `all_mapped` | `104525` | `0.6235` | `0.5251` | `93.22 / 75.55` |
| `bioplex_293t` | `novel_non_string` | `89642` | `0.5713` | `0.5148` | `96.37 / 77.44` |
| `bioplex_293t` | `cold_start_ge1_unseen` | `38792` | `0.6167` | `0.5298` | `96.67 / 79.29` |
| `bioplex_293t` | `cold_start_both_unseen` | `4490` | `0.6238` | `0.5208` | `100.81 / 86.23` |
| `bioplex_hct116` | `all_mapped` | `64613` | `0.6400` | `0.5266` | `97.84 / 73.51` |
| `bioplex_hct116` | `novel_non_string` | `53254` | `0.5776` | `0.5122` | `103.79 / 77.86` |
| `bioplex_hct116` | `cold_start_ge1_unseen` | `22702` | `0.6468` | `0.5247` | `97.99 / 77.74` |
| `bioplex_hct116` | `cold_start_both_unseen` | `2396` | `0.6435` | `0.5265` | `99.11 / 78.69` |

## Track 5A — `e_coli_core` Gene Essentiality (Orth 2011 / Keio Reference Subset)
- `n=50` genes (`11` essential): **Acc=`0.9200`**, **MCC=`0.7597`**, **ROC-AUC=`0.9347`**

## Track 5C — 3-State Bergman vs 4-State Gut-Absorption OGTT ODE
- Healthy fit RMSE: 3-state=`20.15` | **4-state=`4.87`** | exp=`23.17`
- Held-out IGT/T2D RMSE: 3-state=`54.52/111.26` | 4-state=`48.21/108.07` | exp=`49.48/104.63`
