# Wave 3 Cellular Simulation Benchmark Report (P5)
- **Generated:** 2026-12-28T11:05:21.961961+00:00
- **Commit:** `2430c24`

## Stoichiometric Model Verification (`simulated_values` vs `observed_values`)
- **`e_coli_core` (BiGG)**: simulated WT biomass = `0.873922` hr⁻¹ vs published Orth et al. `0.8739` hr⁻¹; FVA@95% flexible reactions = `86/95`.
- **Human `iAB_RBC_283` (BiGG)**: `469` rxns, `342` mets, `346` genes; ATP demand = `ASCL_ATPM_DEMAND`; zero-carbon ATP loop flux = **`-0.0`** (has loop: **`False`**); ATP yield at Glc=1.0 = **`2.0`** (theoretical anaerobic glycolysis = 2.0 ATP/Glc).

## MAPK ODE Identifiability & Initial-Condition Stability
- **Jacobian singular values**: `[5.5548, 1.2276, 1.0674, 0.9319, 0.2851]`
- **Condition number**: `19.48` (lower = better identifiability)
- **15× perturbed IC steady ERK**: `0.56933 ± 0.0001`
