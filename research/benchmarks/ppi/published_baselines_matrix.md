# ASCLEPIA Phase 2 — Published PPI Baselines Literature Matrix

> **Protocol Discipline:** Published numbers from papers are **contextual only** (different organisms, splits, negative sampling, and score thresholds). All head-to-head comparisons in ASCLEPIA reproduce each architecture under **100% identical splits, seeds `[42, 7, 123]`, and training-degree-matched negative sampling**.

| Method | Reference | Input Representation | Uses Graph at Inference? | ASCLEPIA Status |
|---|---|---|---|---|
| **Cosine Similarity** | Standard baseline | Frozen `ESM-2 650M` | No (sequence-only) | Integrated (`engines/protein_engine/ppi.py`) |
| **LogReg / MLP** | Standard pairwise baseline | `|u-v|`, `u*v` on `ESM-2` | No (sequence-only) | Integrated (`run_wave2_benchmarks.py`) |
| **InductivePPIHead** | ASCLEPIA (2026) | LayerNorm + Residual MLP + Cosine Skip | No (sequence-only) | Primary cold-start model |
| **GraphSAGE / GAT** | Hamilton 2017 / Veličković 2018 | 2-layer message passing on `train_pos` | Yes (graph-assisted) | Integrated |
| **PIPR (style)** | Chen et al., *Bioinformatics* 2019 | Siamese Residual Conv + GRU pair encoder | No (sequence-only) | Reproduced in `models/protein/baselines.py` |
| **DPPI (style)** | Hashemifar et al., *Bioinformatics* 2018 | Siamese Conv + random-projection Hadamard | No (sequence-only) | Reproduced in `models/protein/baselines.py` |
| **D-SCRIPT (style)** | Sledzieski et al., *Cell Systems* 2021 | Factorized inter-protein contact map + soft-max pool | No (sequence-only) | Reproduced in `models/protein/baselines.py` |
| **Topsy-Turvy (style)** | Singh et al., *Bioinformatics* 2022 | Sequence head + GLIDE topology auxiliary loss (train-only) | No (sequence-only) | Reproduced in `models/protein/baselines.py` |
| **Network Heuristics** | CN / Jaccard / Adamic-Adar / RA | Training-graph topology only | Yes (fails on unseen–unseen!) | Integrated (`compute_network_only_heuristics`) |
| **ESM-2 650M LoRA** | End-to-end PEFT | Fine-tuned `ESM-2 650M` fp16 LoRA | No (sequence-only) | External Colab run (`0.7233`, `reported_external_colab_run`) |
