# ASCLEPIA `v4.0.0` Flagship Demonstrations Report (Auto-Generated)
- **Git Commit:** `18d0c1f89f4b1345404bb5f67370ed15d80ed346` (`git_dirty=False`)
- **Policy:** Strictly `in_silico_only=True`, `experimentally_validated=False`, `clinical_use_permitted=False`.

## Flagship 1 — `KRAS p.G12D` Variant → Cellular Consequence
- **Supported hops:** `6` / `8` | **Stopped honestly at:** `cell_to_tissue`
- **MC propagated uncertainty (supported hops):** mean=`0.0946`, 95% CI `[0.0307, 0.1799]`

## Flagship 2 — Multi-Omics TME (`TCGA-BRCA` & `TCGA-LUAD` LOMO Ablation)
- **BRCA:** full=`0.1971`, LOMO `ΔR²={'cna': -0.0093, 'mrna': 0.1353}`, helpful=`['mrna']`
- **LUAD:** full=`0.1574`, LOMO `ΔR²={'cna': -0.0249, 'mrna': 0.1443}`, helpful=`['mrna']`

## Flagship 3 — 3-State vs 4-State vs 5-State Hepatic/Beta OGTT ODE
- **3-state Bergman RMSE:** `{'healthy': 32.38, 'igt': 69.34, 't2d': 121.18}`
- **4-state Gut-Abs RMSE:** `{'healthy': 28.08, 'igt': 69.48, 't2d': 124.36}`
- **5-state Hepatic+Beta RMSE:** **`{'healthy': 1.09, 'igt': 14.85, 't2d': 43.01}`** *(regime-fitted expressiveness check)*

## Human `RECON1` & `v4.0` Pathway Templates
- `RECON1`: `{'present': True, 'n_reactions': 3741, 'n_metabolites': 2766, 'n_genes': 1905}`
- Pathways: `{'pi3k_akt': {'PI3K': 0.5783, 'PIP3': 0.384, 'AKT_active': 0.6212}, 'p53_mdm2_p21': {'p53': 0.6167, 'MDM2': 0.6132, 'p21': 0.7171}, 'g1_s_cycle': {'CyclinD_CDK4': 0.5821, 'E2F': 0.7007}}`
- **`ScientificCriticAgent` Audit:** ALL 4 FLAGSHIPS PASSED (`['flagship_1', 'flagship_2_brca', 'flagship_2_luad', 'flagship_3']`).
