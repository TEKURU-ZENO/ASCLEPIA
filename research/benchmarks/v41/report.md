# ASCLEPIA `v4.1.0` Deeper Science Closure Report (Auto-Generated)
- **Git Commit:** `4dbb11baab6c0aad29f1f10132626943a716024d` (`git_dirty=False`, `run_grade=release_clean`)

## 1. Full Human `RECON1` Sparse HiGHS LP FBA
- **Size:** `3741` reactions, `2766` metabolites, `1905` genes
- **WT:** `status=optimal`, `obj=0.0`, `max_residual=5.66e-09`
- **Central-carbon KOs evaluated:** `16` genes

## 2. Exact Degree-Matched `BioPlex 3.0` Hub-Tertiles & Assay-Aware Calibration
- **`293T → HCT116` Assay-Aware Calibration:** ECE **`0.2598 → 0.0292`** | Brier **`0.3097 → 0.2325`**
- **293T degree gap:** `0.0` | **HCT116 degree gap:** `0.0`

## 3. ClinVar 60-Gene Missense Coordinate Coverage Breakdown
- `{'gene_missing_in_uniprot_ppi4': 1781, 'exact_canonical_wt_match': 821}` (matched genes=`22`, missing=`38`, isoform mismatch=`0`)

## 4. 5-State Hepatic+Beta OGTT ODE LOO CV & Sensitivity
- **LOO CV RMSE (mg/dL):** `{'healthy': 2.89, 'igt': 18.77, 't2d': 54.91}` (`clinical_use_permitted=False`)
