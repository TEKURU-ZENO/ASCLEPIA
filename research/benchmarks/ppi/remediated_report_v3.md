# Remediated PPI Benchmark Report (`v3.0` — Audit-Verified)

- **Artifact manifest**: [`research/results/manifests/ppi_remediated_v3.json`](../../results/manifests/ppi_remediated_v3.json)
- **Ledger**: [`research/results/benchmark_ledger.jsonl`](../../results/benchmark_ledger.jsonl)
- **Dataset**: 250 reviewed *Homo sapiens* UniProtKB Swiss-Prot proteins × 3,837 unique **STRING v12 functional association edges (`combined_score >= 700`)** — *explicitly NOT exclusively direct physical binding*.
- **Split**: Strict node-disjoint (`test_node_frac=0.25`, 3 fixed seeds `[42, 7, 123]`), **zero invalid fallback**, **zero held-out nodes in training message passing or training supervision**.
- **Degree-matching diagnostics (seed 42)**: `1,716 / 1,716` exact training-degree bin matches (`q33=13, q66=24`), **`0` fallbacks**.

## Historical vs. Remediated Comparison

| Run | Status | Negative Population | `InductivePPIHead` (`ESM-2 650M`) |
|---|---|---|---|
| `ppi_inductive_v21_old` (`2f0888e`) | `superseded_historical` | Unmatched `set(range(n_nodes))` *(shortcut bug)* | `0.8430 ± 0.0268` |
| **`ppi_inductive_remediated_v3`** | **`current_verified`** | Endpoint-matched random (`any_unseen`) | **`0.8182 ± 0.0219`** (`-0.0248`) |
| **`ppi_inductive_remediated_v3`** | **`current_verified`** | **Training-degree bin matched (`any_unseen`)** | **`0.7774 ± 0.0237`** (`-0.0656`) |

## Full Remediated 3-Seed Results (`degree_matched`, `ESM-2 650M` 1,280-d)

| Model | Family | `primary_any_unseen` ROC-AUC | `seen_unseen` ROC-AUC | `unseen_unseen` ROC-AUC | PR-AUC (primary) | ECE (primary) |
|---|---|---|---|---|---|---|
| `Cosine` | `sequence_only` | `0.5507 ± 0.0160` | `0.5397 ± 0.0058` | `0.5658 ± 0.0259` | `0.5717` | `0.4403` |
| `GraphSAGE` | `graph_assisted` | `0.4977 ± 0.0105` | `0.5077 ± 0.0093` | `0.5648 ± 0.0201` | `0.5029` | `0.4488` |
| `GATPPI` | `graph_assisted` | `0.6184 ± 0.0339` | `0.6389 ± 0.0265` | `0.5923 ± 0.0505` | `0.6224` | `0.3801` |
| **`InductivePPIHead`** | **`sequence_only`** | **`0.7774 ± 0.0237`** | **`0.8381 ± 0.0142`** | **`0.7556 ± 0.0385`** | **`0.7674`** | **`0.1725`** |

## Encoder Ablation (`degree_matched`, `InductivePPIHead`)
- `biophysical_128d`: primary **`0.6508 ± 0.0189`** · `unseen_unseen` `0.6408 ± 0.0272`
- **`esm2_t33_650M_1280d`**: primary **`0.7774 ± 0.0237` (`+0.1266`)** · `unseen_unseen` **`0.7556 ± 0.0385` (`+0.1148`)**

## Remaining Scope Boundaries
- Sequence-cluster-disjoint (homology-aware) splits and external physical-binding datasets (e.g., BioGRID/IntAct) are the next P3 expansion steps.
- Scales PPI-2 (1k–3k proteins) and PPI-3/4 (5k–10k+ proteins) remain future scaling stages.
