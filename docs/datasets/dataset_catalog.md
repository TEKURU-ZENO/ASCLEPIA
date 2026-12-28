# ASCLEPIA v1.0 Dataset Catalog

All large datasets and model weights are excluded from Git (`.gitignore`). Provenance, checksums, and licenses are tracked in `data/registry/datasets.json`.

| Dataset ID | Scale | Type | Source / License | Notes |
|---|---|---|---|---|
| `asclepia_ref_proteins_v0.2` | Proteome | Curated minimal fixture (16 proteins, 24 edges) | Public domain IDs / Apache-2.0 | Human signaling proteins (KRAS, TP53, BRAF, EGFR, etc.) for offline unit/benchmark tests. |
| `asclepia_ref_cds_v0.3` | Genome | Curated minimal CDS fixture (3 transcripts) | GRCh38-aligned windows / Apache-2.0 | Exact KRAS exon 2 (`c.35G>A -> p.G12D`) and TP53/BRAF hotspot windows. |
| `asclepia_human_core_v0.4` | Cell | Built-in stoichiometric model | Internal / Apache-2.0 | 17-reaction redox-balanced central carbon metabolism model. |
| `asclepia_synthetic_multiomics_v0.5` | Multi-Omics | Synthetic matched 4-omics cohort | Programmatically generated | Explicitly tagged synthetic; guarantees matched sample alignment for testing. |
| `asclepia_synthetic_visium_v0.6` | Tissue | Synthetic 2D Visium-style grid | Programmatically generated | Tumor core / immune niche / stroma grid with curated LR genes. |
