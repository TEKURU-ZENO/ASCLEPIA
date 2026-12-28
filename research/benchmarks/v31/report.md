# ASCLEPIA v3.1.0-science Upgrade Report
- **Generated:** 2026-12-28T11:34:53.344462+00:00
- **Commit:** `036f3e2`
- **Policy:** Strictly `in_silico_only=True`, `experimentally_validated=False`.

## 1. Protein Intelligence — Post-Hoc Temperature Scaling Calibration (PPI-2, 1,000 proteins)
- **ROC-AUC (unchanged):** `0.7928` | **Temperatures:** `[3.9657, 4.5004, 4.3318]`
- **ECE:** `0.2258` → **`0.0705`** (`-0.1553`)
- **Brier Score:** `0.2449` → **`0.191`**
- **External EBI IntAct non-STRING check:** `{'n_intact_overlap_proteins': 0, 'n_novel_not_in_string700': 0}`

## 2. Genome — `NT-500M` LoRA Fine-Tuning (ClinVar Gene-Grouped Split) & Live Ensembl VEP
- **LoRA:** `0.0341%` trainable (`1.15 GB` VRAM, loss `0.6894 → 0.1127`)
- **Held-out genes `['PTEN', 'TP53']` ROC-AUC:** **`0.5516`** (PR-AUC `0.6082`)
- **Live Ensembl VEP verified:** `6` canonical cancer variants cached

## 3. Multi-Omics ComBat Harmonization & Real Cross-Scale Gated Fusion
- **TCGA-LUAD zero-shot `mRNA → RPPA` R@5:** `0.0879` → **`0.0782`** (`-0.0097`)
- **Real TCGA-BRCA RPPA R² (3-seed):** CNA `0.0563` | mRNA `0.1734` | Naive concat `0.1517` | **Gated CV fusion `0.172`**

## 4. Full-Scale Multi-Scale Knowledge Graph
- **Nodes:** `2326` | **Edges:** `3535` | **Breakdown:** `{'Pathway': 4, 'Tissue': 3, 'CellType': 3, 'Gene': 1016, 'Protein': 1016, 'Drug': 5, 'Metabolite': 147, 'Reaction': 121, 'Disease': 3, 'Transcript': 8}`
