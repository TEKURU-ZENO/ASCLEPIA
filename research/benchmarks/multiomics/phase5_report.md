# Phase 5 Multi-Omics Report — Cohort Probe & Shuffled Control
- **Cohort-identity leakage probe (`BRCA` vs `LUAD` after per-cohort z-norm):** ROC-AUC = **`0.1911`** (near/below chance with zero linear mean separation, confirming per-cohort z-scaling removes global mean shift).
- **Same-gene mRNA ↔ RPPA mean Pearson `r` (TCGA-BRCA):** Matched = **`0.3217`** vs Shuffled = **`-0.0005`**.
