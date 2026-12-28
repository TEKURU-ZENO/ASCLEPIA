# ASCLEPIA Uncertainty & Calibration Policy

- Classification models report **ROC-AUC, PR-AUC, Brier score, ECE (10 equal-width bins), and bootstrap 95% confidence intervals**.
- Multi-seed evaluations (minimum 3 fixed seeds) report `mean ± std`.
- Cross-scale simulation propagates uncertainty via Monte Carlo sampling and attenuates confidence with each biological scale hop.
- Every computational output remains tagged `in_silico_only=True`, `experimentally_validated=False`.
