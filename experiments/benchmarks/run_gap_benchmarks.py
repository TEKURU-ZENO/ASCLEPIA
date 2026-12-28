"""Real-world gap-closing benchmarks across Engines 01, 02 (ESM-2), 04 (TCGA-BRCA), and 05 (10x Visium).

All computation runs 100% locally inside the sandbox using downloaded public datasets in
data/raw/real_world/ and the locally cached facebook/esm2_t6_8M_UR50D foundation model.
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.io import mmread
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.registry.dataset_registry import DatasetMetadata, DatasetRegistry
from core.schemas.contracts import EngineInput
from engines.genome_engine.evolution import pairwise_k2p_matrix, shannon_conservation, upgma_newick
from engines.multiomics_engine import MultiOmicsEngine
from engines.protein_engine.embeddings import ProteinEmbeddingExtractor
from engines.protein_engine.ppi import build_ppi_graph, train_and_evaluate_ppi
from engines.tissue_engine.spatial import build_spatial_graph, compute_morans_i
from models.protein.ppi_gnn import GATPPI, GraphSAGEPPI
from models.spatial.spatial_gnn import NonSpatialMLP, SpatialDomainGCN

RAW_DIR = ROOT / "data" / "raw" / "real_world"
OUT_JSON = ROOT / "experiments" / "results" / "gap_benchmarks_v1.json"


def benchmark_esm2_inductive_ppi() -> dict[str, Any]:
    """Compare pretrained ESM-2 (8M, UR50D) vs bulk biophysical embeddings on real STRING v12."""
    up = json.loads((RAW_DIR / "uniprot_human_signaling.json").read_text(encoding="utf-8"))["proteins"]
    st = json.loads((RAW_DIR / "string_human_ppi_700.json").read_text(encoding="utf-8"))["edges"]
    ids = [p["protein_id"] for p in up]
    seqs = [p["sequence"] for p in up]
    edges = [(e["source_uniprot"], e["target_uniprot"], float(e["combined_score"])) for e in st]

    # Load cached ESM-2 (local_files_only=True — zero network!)
    esm_ext = ProteinEmbeddingExtractor(
        embedding_dim=320,
        provider="esm2",
        huggingface_id="facebook/esm2_t6_8M_UR50D",
        use_pretrained_if_cached=True,
        cache_dir=ROOT / "data" / "embeddings" / "esm2_real_bench",
    )
    if esm_ext._hf_model is None:
        return {"skipped": "Pretrained ESM-2 not loaded from local cache."}

    # Move ESM-2 to CUDA if available for speed
    device = "cuda" if torch.cuda.is_available() else "cpu"
    esm_ext._hf_model.to(device)
    embs_list = []
    with torch.no_grad():
        for seq in seqs:
            toks = esm_ext._hf_tokenizer(seq, return_tensors="pt", truncation=True, max_length=1022)
            toks = {k: v.to(device) for k, v in toks.items()}
            h = esm_ext._hf_model(**toks).last_hidden_state.squeeze(0)[1:-1].mean(dim=0).cpu().numpy().astype(np.float32)
            h /= np.linalg.norm(h) + 1e-8
            embs_list.append(h)
    embs = np.vstack(embs_list)

    # Check embedding anisotropy / separability on positives vs random negatives
    data, graph, _ = build_ppi_graph(ids, embs, edges)
    pos_pairs = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in data.edge_index.t().tolist() if int(u) != int(v)}
    rng = np.random.default_rng(42)
    pos_cos = [float(np.dot(embs[u], embs[v])) for u, v in sorted(pos_pairs)]
    neg_cos = []
    while len(neg_cos) < len(pos_cos):
        u, v = int(rng.integers(len(ids))), int(rng.integers(len(ids)))
        if u != v and (min(u, v), max(u, v)) not in pos_pairs:
            neg_cos.append(float(np.dot(embs[u], embs[v])))

    seeds = [42, 7, 123]
    models_out: dict[str, Any] = {}
    for arch in ("graphsage", "gat"):
        rocs, prs, briers, b_rocs, b_prs = [], [], [], [], []
        for s in seeds:
            r = train_and_evaluate_ppi(
                data, architecture=arch, hidden_dim=64, dropout=0.2, epochs=70, learning_rate=0.004, test_node_frac=0.25, seed=s
            )
            rocs.append(r["gnn_metrics"]["roc_auc"])
            prs.append(r["gnn_metrics"]["pr_auc"])
            briers.append(r["gnn_metrics"]["brier_score"])
            b_rocs.append(r["baseline_cosine_metrics"]["roc_auc"])
            b_prs.append(r["baseline_cosine_metrics"]["pr_auc"])
        models_out[arch] = {
            "roc_auc_mean": round(float(np.mean(rocs)), 4),
            "roc_auc_std": round(float(np.std(rocs)), 4),
            "pr_auc_mean": round(float(np.mean(prs)), 4),
            "brier_mean": round(float(np.mean(briers)), 4),
            "per_seed_roc_auc": rocs,
        }
        if arch == "gat":
            models_out["cosine_baseline"] = {
                "roc_auc_mean": round(float(np.mean(b_rocs)), 4),
                "roc_auc_std": round(float(np.std(b_rocs)), 4),
                "pr_auc_mean": round(float(np.mean(b_prs)), 4),
            }

    # Also compute transductive edge-split with ESM-2 features
    all_pos = sorted(pos_pairs)
    perm = rng.permutation(len(all_pos))
    n_te = max(10, len(all_pos) // 5)
    te_pos, tr_pos = [all_pos[i] for i in perm[:n_te]], [all_pos[i] for i in perm[n_te:]]
    neg_pool: list[tuple[int, int]] = []
    seen_neg: set[tuple[int, int]] = set()
    while len(neg_pool) < len(all_pos):
        u, v = int(rng.integers(len(ids))), int(rng.integers(len(ids)))
        if u != v:
            e = (min(u, v), max(u, v))
            if e not in pos_pairs and e not in seen_neg:
                seen_neg.add(e)
                neg_pool.append(e)
    tr_neg, te_neg = neg_pool[n_te:], neg_pool[:n_te]
    mp = torch.tensor([[u for u, v in tr_pos] + [v for u, v in tr_pos], [v for u, v in tr_pos] + [u for u, v in tr_pos]], dtype=torch.long)
    tr_l = torch.tensor([[u for u, v in tr_pos + tr_neg], [v for u, v in tr_pos + tr_neg]], dtype=torch.long)
    tr_y = torch.tensor([1.0] * len(tr_pos) + [0.0] * len(tr_neg))
    te_l = torch.tensor([[u for u, v in te_pos + te_neg], [v for u, v in te_pos + te_neg]], dtype=torch.long)
    te_y = np.array([1] * len(te_pos) + [0] * len(te_neg))
    trans: dict[str, Any] = {}
    for t_name, t_cls in (("graphsage", GraphSAGEPPI), ("gat", GATPPI)):
        torch.manual_seed(42)
        m = t_cls(data.x.size(1), 64)
        opt = torch.optim.Adam(m.parameters(), lr=0.008)
        fn = torch.nn.BCEWithLogitsLoss()
        for _ in range(80):
            opt.zero_grad()
            fn(m(data.x, mp, tr_l), tr_y).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            sc = torch.sigmoid(m(data.x, mp, te_l)).numpy()
        trans[t_name] = {
            "roc_auc": round(float(roc_auc_score(te_y, sc)), 4),
            "pr_auc": round(float(average_precision_score(te_y, sc)), 4),
        }

    return {
        "encoder": "facebook/esm2_t6_8M_UR50D",
        "device": device,
        "embedding_dim": int(embs.shape[1]),
        "n_proteins": len(ids),
        "n_unique_edges": len(all_pos),
        "mean_cosine_pos": round(float(np.mean(pos_cos)), 4),
        "mean_cosine_neg": round(float(np.mean(neg_cos)), 4),
        "inductive_node_disjoint_3seeds": models_out,
        "transductive_edge_split": trans,
    }


def benchmark_tp53_vertebrate_phylogeny() -> dict[str, Any]:
    """Compute real vertebrate TP53 conservation, pairwise K2P distances & UPGMA tree."""
    data = json.loads((RAW_DIR / "ensembl_tp53_orthologs.json").read_text(encoding="utf-8"))
    pairs = data.get("pairwise_alignments", {})
    if len(pairs) < 3:
        return {"skipped": f"Only {len(pairs)} ortholog species present."}

    # Compute exact gap-stripped ungapped pairwise % identity & shared-column DNA K2P distances
    species = sorted(pairs.keys())
    pct_ids = {sp: round(float(pairs[sp]["perc_id"]), 2) for sp in species}

    # Build a common ungapped human-indexed alignment (keep columns where human is non-gap)
    human_ref = next(iter(pairs.values()))["human_align_seq"].replace("-", "")
    common_len = len(human_ref)
    aligned_by_species: dict[str, str] = {"human": human_ref}
    for sp, info in pairs.items():
        h_aln = info["human_align_seq"]
        t_aln = info["target_align_seq"]
        projected = "".join(tb for hb, tb in zip(h_aln, t_aln) if hb != "-")
        if len(projected) == common_len:
            aligned_by_species[sp] = projected

    names = sorted(aligned_by_species.keys())
    seqs = [aligned_by_species[n] for n in names]
    # Keep columns where all species have non-gap A/C/G/T
    clean_cols = [
        c for c in range(common_len) if all(s[c] in "ACGT" for s in seqs)
    ]
    trimmed = ["".join(s[c] for c in clean_cols) for s in seqs]
    cons = shannon_conservation(trimmed)
    dm = pairwise_k2p_matrix(names, trimmed)
    tree = upgma_newick(dm["names"], dm["matrix"])
    return {
        "source": data["source"],
        "n_species": len(names),
        "species": names,
        "ensembl_percent_identity_vs_human": pct_ids,
        "shared_ungapped_dna_columns": len(clean_cols),
        "mean_shannon_conservation": cons["mean_conservation"],
        "k2p_distance_matrix": dm,
        "upgma_newick_tree": tree,
    }


def benchmark_tcga_brca_multiomics() -> dict[str, Any]:
    """Benchmark Engine 04 PoE-VAE & contrastive retrieval on real matched TCGA-BRCA 3-omics."""
    path = RAW_DIR / "tcga_brca_matched_multiomics.json"
    if not path.exists():
        return {"skipped": "TCGA-BRCA file missing."}
    raw = json.loads(path.read_text(encoding="utf-8"))
    sids = raw["sample_ids"]
    raw_subtypes = raw["subtypes"]

    # Keep samples with known PAM50 subtypes for fair ARI evaluation
    valid_idx = [i for i, st in enumerate(raw_subtypes) if st and st != "Unknown"]
    if len(valid_idx) < 40:
        valid_idx = list(range(len(sids)))
    kept_sids = [sids[i] for i in valid_idx]
    kept_subtypes = [raw_subtypes[i] for i in valid_idx]
    uniq_sub = sorted(set(kept_subtypes))
    st_to_id = {st: idx for idx, st in enumerate(uniq_sub)}
    labels = [st_to_id[st] for st in kept_subtypes]

    matrices: dict[str, np.ndarray] = {}
    for mod, rows in raw["matrices"].items():
        arr = np.array(
            [[np.nan if v is None else float(v) for v in rows[i]] for i in valid_idx],
            dtype=np.float32,
        )
        matrices[mod] = arr

    eng = MultiOmicsEngine()
    out = eng.run(
        EngineInput(
            task="integrate",
            payload={
                "sample_ids_by_modality": {m: kept_sids for m in matrices},
                "matrices": matrices,
                "labels": labels,
                "latent_dim": 8,
                "hidden_dim": 48,
                "epochs": 90,
            },
            seed=42,
        )
    )
    res = out.results
    subtype_counts = {st: kept_subtypes.count(st) for st in uniq_sub}
    return {
        "source": raw["source"],
        "n_samples_with_subtype": len(kept_sids),
        "subtype_counts": subtype_counts,
        "feature_dims": {m: int(matrices[m].shape[1]) for m in sorted(matrices)},
        "poe_vae": res["poe_vae"],
        "contrastive_retrieval": res["contrastive_retrieval"],
        "baselines": res["baselines"],
    }


def benchmark_10x_visium_mouse_brain() -> dict[str, Any]:
    """Benchmark Engine 05 on real 10x Genomics Visium V1_Mouse_Brain_Sagittal_Anterior."""
    base = RAW_DIR / "visium_mouse_brain"
    mtx_path = base / "filtered_feature_bc_matrix" / "matrix.mtx.gz"
    bc_path = base / "filtered_feature_bc_matrix" / "barcodes.tsv.gz"
    feat_path = base / "filtered_feature_bc_matrix" / "features.tsv.gz"
    pos_path = base / "spatial" / "tissue_positions_list.csv"
    if not (mtx_path.exists() and bc_path.exists() and feat_path.exists() and pos_path.exists()):
        return {"skipped": "10x Visium mouse brain extracted files not found."}

    with gzip.open(bc_path, "rt", encoding="utf-8") as fh:
        barcodes = [line.strip() for line in fh]
    with gzip.open(feat_path, "rt", encoding="utf-8") as fh:
        genes = [line.strip().split("\t")[1] for line in fh]

    pos_map: dict[str, tuple[int, float, float]] = {}
    with pos_path.open("r", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if len(row) >= 6:
                pos_map[row[0]] = (int(row[1]), float(row[4]), float(row[5]))

    mat_csc = mmread(mtx_path).tocsc()  # genes x spots
    # Filter to in-tissue spots with valid coordinates
    valid_spots = [i for i, b in enumerate(barcodes) if b in pos_map and pos_map[b][0] == 1]
    coords = np.array([[pos_map[barcodes[i]][1], pos_map[barcodes[i]][2]] for i in valid_spots], dtype=np.float32)

    # Select top 100 highly variable genes efficiently via sparse moments
    sub_csc = mat_csc[:, valid_spots].T.tocsr()  # spots x genes
    # Normalize log1p CPM-like
    totals = np.asarray(sub_csc.sum(axis=1)).ravel()
    totals = np.maximum(totals, 1.0)
    # Compute gene means/vars on dense subset of top-expressed 800 genes (fast & exact!)
    gene_sums = np.asarray(sub_csc.sum(axis=0)).ravel()
    top800 = np.argsort(-gene_sums)[:800]
    dense = sub_csc[:, top800].toarray().astype(np.float32)
    dense = np.log1p(dense / totals[:, None] * 1e4)
    gvar = dense.var(axis=0)
    top_hvg_local = np.argsort(-gvar)[:100]
    X_hvg = dense[:, top_hvg_local]
    hvg_names = [genes[int(top800[int(j)])] for j in top_hvg_local]

    # Subsample 800 spots deterministically for fast CPU benchmark while keeping dense tissue geometry
    rng = np.random.default_rng(42)
    n_sub = min(800, X_hvg.shape[0])
    sidx = np.sort(rng.choice(X_hvg.shape[0], size=n_sub, replace=False))
    X_sub = X_hvg[sidx]
    c_sub = coords[sidx]
    c_norm = (c_sub - c_sub.mean(axis=0)) / (c_sub.std(axis=0) + 1e-6)
    X_z = (X_sub - X_sub.mean(axis=0)) / (X_sub.std(axis=0) + 1e-6)

    # Build real k-NN spatial graph (k=6 hexagonal Visium lattice!)
    data, edges = build_spatial_graph(c_norm, X_z, method="knn", k_neighbors=6)

    # Compute real Moran's I spatial autocorrelation across top 100 HVGs
    morans = {hvg_names[j]: compute_morans_i(X_sub[:, j], edges) for j in range(len(hvg_names))}
    top_morans = sorted(morans.items(), key=lambda kv: kv[1], reverse=True)[:10]

    # Unsupervised reference tissue domains via PCA+KMeans (k=5 anatomical regions proxy)
    pcs = PCA(n_components=15, random_state=42).fit_transform(X_z)
    pseudo_domains = KMeans(n_clusters=5, n_init=10, random_state=42).fit_predict(pcs)

    # Compare SpatialDomainGCN vs NonSpatialMLP on held-out 30% spots!
    perm = rng.permutation(n_sub)
    n_te = int(round(n_sub * 0.3))
    te_mask = np.zeros(n_sub, dtype=bool)
    te_mask[perm[:n_te]] = True
    tr_t = torch.tensor(~te_mask, dtype=torch.bool)
    te_t = torch.tensor(te_mask, dtype=torch.bool)
    y_t = torch.tensor(pseudo_domains, dtype=torch.long)

    torch.manual_seed(42)
    gcn = SpatialDomainGCN(X_z.shape[1], 32, 5)
    opt_g = torch.optim.Adam(gcn.parameters(), lr=0.01, weight_decay=5e-4)
    gcn.train()
    for _ in range(90):
        opt_g.zero_grad()
        torch.nn.functional.cross_entropy(gcn(data.x, data.edge_index)[tr_t], y_t[tr_t]).backward()
        opt_g.step()
    gcn.eval()
    with torch.no_grad():
        gcn_pred = gcn(data.x, data.edge_index).argmax(dim=-1).numpy()
    gcn_acc = round(float(np.mean(gcn_pred[te_mask] == pseudo_domains[te_mask])), 4)

    torch.manual_seed(42)
    mlp = NonSpatialMLP(X_z.shape[1], 32, 5)
    opt_m = torch.optim.Adam(mlp.parameters(), lr=0.01, weight_decay=5e-4)
    mlp.train()
    for _ in range(90):
        opt_m.zero_grad()
        torch.nn.functional.cross_entropy(mlp(data.x)[tr_t], y_t[tr_t]).backward()
        opt_m.step()
    mlp.eval()
    with torch.no_grad():
        mlp_pred = mlp(data.x).argmax(dim=-1).numpy()
    mlp_acc = round(float(np.mean(mlp_pred[te_mask] == pseudo_domains[te_mask])), 4)

    return {
        "source": "10x Genomics Visium V1_Mouse_Brain_Sagittal_Anterior (Space Ranger v1.1.0)",
        "full_tissue_shape": [len(valid_spots), len(genes)],
        "benchmarked_subset": [n_sub, len(hvg_names)],
        "n_spatial_edges": len(edges),
        "mean_morans_i_top100_hvg": round(float(np.mean(list(morans.values()))), 4),
        "top_10_spatially_variable_genes": [{"gene": g, "morans_i": v} for g, v in top_morans],
        "domain_label_note": "PCA+KMeans (k=5) anatomical expression domains (no manual pathologist annotations bundled).",
        "spatial_gcn_test_accuracy": gcn_acc,
        "non_spatial_mlp_test_accuracy": mlp_acc,
        "spatial_gain": round(gcn_acc - mlp_acc, 4),
    }


def register_gap_datasets() -> None:
    dreg = DatasetRegistry(ROOT / "data" / "registry" / "datasets.json")
    for did, name, scale, src, lic, path in (
        ("ensembl_tp53_orthologs_v1", "Ensembl Vertebrate TP53 Ortholog Alignments", "genome", "https://rest.ensembl.org", "Apache-2.0 / Open", RAW_DIR / "ensembl_tp53_orthologs.json"),
        ("tcga_brca_pancan_3omics_v1", "TCGA-BRCA PanCancer Atlas Matched 3-Omics (cBioPortal)", "multiomics", "https://www.cbioportal.org/study/summary?id=brca_tcga_pan_can_atlas_2018", "TCGA Open Access", RAW_DIR / "tcga_brca_matched_multiomics.json"),
        ("10x_visium_mouse_brain_ant_v1", "10x Genomics Visium V1 Mouse Brain Sagittal Anterior", "tissue", "https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Mouse_Brain_Sagittal_Anterior/", "10x Genomics CC BY 4.0", RAW_DIR / "visium_mouse_brain" / "spatial" / "tissue_positions_list.csv"),
    ):
        if path.exists():
            dreg.register(
                DatasetMetadata(
                    dataset_id=did, name=name, version="1.0", source=src, license=lic,
                    scale=scale, format="json" if path.suffix == ".json" else "csv",
                    path=str(path), is_synthetic_or_fixture=False, tags=["real_world", "gap_benchmark"],
                )
            )


def main() -> None:
    register_gap_datasets()
    res = {
        "benchmark_type": "real_world_gap_closure_benchmarks",
        "engine_02_esm2_vs_string_v12": benchmark_esm2_inductive_ppi(),
        "engine_01_tp53_vertebrate_phylogeny": benchmark_tp53_vertebrate_phylogeny(),
        "engine_04_tcga_brca_multiomics": benchmark_tcga_brca_multiomics(),
        "engine_05_10x_visium_mouse_brain": benchmark_10x_visium_mouse_brain(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
