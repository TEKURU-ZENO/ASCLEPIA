# ASCLEPIA `v4.1.1` Scientific Foundation Remediation Report (Auto-Generated)
- **Git Commit:** `c45d03cbcc4025cba65e77664793e019e395f03d` (`git_dirty=False`, `run_grade=release_clean`)

## 1. Corrected Human `RECON1` (`ATPM` Objective & Minimal Glucose Media)
- **Replaced default objective:** `S6T14g` → `ATPM_ASCLEPIA_OBJ` (`atp_c + h2o_c -> adp_c + h_c + pi_c`)
- **Zero-carbon loop check:** `1000.0` (`loop_free=False`)
- **Anaerobic ATP/Glc:** **`1000.0`** | **Aerobic ATP/Glc:** **`1000.0`** | `max_residual=9.31e-10`

## 2. Duplicate-Free, Disjoint `BioPlex 3.0` Calibration Verification
- **`293T` held-out (`n=10,000` pos):** ECE **`0.2661 → 0.036`**, duplicates=`0`, collisions=`0`, gap=`0.88`
- **`HCT116`-only (`0` pair overlap w/ `293T`):** ECE **`0.3042 → 0.0294`**, ROC=`0.5857`, duplicates=`0`, collisions=`0`
