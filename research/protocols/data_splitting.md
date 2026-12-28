# ASCLEPIA Data Splitting Protocol

1. **PPI Link Prediction**:
   - **Transductive**: Edge-disjoint split (`70%` train / `10%` val / `20%` test). Test edges are absent from message-passing.
   - **Inductive (primary)**: Node-disjoint split. Zero `test_nodes` appear in `train_pos`, `train_neg`, or `train_mp_edge_index`.
   - **Endpoint matching**: Primary inductive `test_neg` MUST satisfy `(u in test_nodes or v in test_nodes)`.
   - **Subgroups**: Always report `seen_unseen` and `unseen_unseen` separately.
   - **No invalid fallback**: If a random partition yields insufficient edges, redraw the node partition deterministically or raise — never move held-out edges arbitrarily.
2. **Genomics / Variants**: Group-split by **gene** (and sequence family where available).
3. **Multi-Omics**: Split strictly by **patient/sample ID** (never duplicate patient across splits).
4. **Spatial Tissue**: Prefer **spatially blocked** or **separate-slide** holdouts for generalization claims.
