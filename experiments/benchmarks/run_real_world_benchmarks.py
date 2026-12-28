"""Real-world dataset benchmarking suite for ASCLEPIA core engines (Engines 01, 02, 03, 04).

Uses downloaded public biological datasets in data/raw/real_world/:
- UniProtKB Swiss-Prot + STRING v12 (Engine 02 — Protein Intelligence)
- BiGG Models e_coli_core (Engine 03 — Cellular Simulation, Orth et al. 2010)
- Ensembl GRCh38 CDS + vertebrate TP53 orthologs + NCBI ClinVar (Engine 01 — Genome & Evolution)
- 10x Genomics PBMC (bundled in scanpy.datasets.pbmc68k_reduced) (Engine 03 GRN & Engine 04 proxy)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.registry.dataset_registry import DatasetMetadata, DatasetRegistry
from core.schemas.contracts import EngineInput
from engines.cellular_engine.dynamics import analyze_expression_and_grn
from engines.cellular_engine.metabolism import (
    MetabolicModel,
    Reaction,
    compare_knockout,
    flux_variability_analysis,
    solve_fba,
)
from engines.genome_engine.evolution import pairwise_k2p_matrix, shannon_conservation, upgma_newick
from engines.genome_engine.variants import apply_cds_mutation, grantham_distance
from engines.multiomics_engine import MultiOmicsEngine
from engines.protein_engine import ProteinIntelligenceEngine
from engines.protein_engine.ppi import build_ppi_graph, train_and_evaluate_ppi
from models.genome.variant_classifier import VariantImpactClassifier

RAW_DIR = ROOT / "data" / "raw" / "real_world"
OUT_JSON = ROOT / "experiments" / "results" / "real_world_benchmark_v1.json"


def _load_bigg_model(path: Path) -> MetabolicModel:
    """Convert an official BiGG Models JSON file into ASCLEPIA's MetabolicModel dataclass."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    rxns: list[Reaction] = []
    obj_id = ""
    for r in raw["reactions"]:
        gpr = (r.get("gene_reaction_rule") or "").strip()
        # Normalize BiGG gene IDs (keep alphanumeric/underscore only for Python AST evaluation)
        gpr_norm = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", lambda m: m.group(1) if m.group(1) in {"and", "or"} else m.group(1).upper(), gpr)
        # Validate AST-safety; replace rare invalid IDs cleanly
        if gpr_norm:
            try:
                import ast

                ast.parse(gpr_norm, mode="eval")
            except SyntaxError:
                gpr_norm = ""
        rxn = Reaction(
            reaction_id=r["id"],
            name=r.get("name", r["id"]),
            stoichiometry={k: float(v) for k, v in r["metabolites"].items()},
            lower_bound=float(r["lower_bound"]),
            upper_bound=float(r["upper_bound"]),
            gpr=gpr_norm,
            pathway=r.get("subsystem") or "central_carbon",
        )
        rxns.append(rxn)
        if float(r.get("objective_coefficient", 0.0)) > 0.0:
            obj_id = r["id"]
    if not obj_id:
        obj_id = rxns[-1].reaction_id
    return MetabolicModel(
        model_id=raw.get("id", "bigg_e_coli_core"),
        name=raw.get("name", "BiGG E. coli Core"),
        reactions=rxns,
        objective_reaction_id=obj_id,
        description="Official BiGG Models e_coli_core stoichiometric model (Orth et al., 2010).",
    )


def benchmark_uniprot_string() -> dict[str, Any]:
    up_path = RAW_DIR / "uniprot_human_signaling.json"
    st_path = RAW_DIR / "string_human_ppi_700.json"
    if not (up_path.exists() and st_path.exists()):
        return {"skipped": "UniProt/STRING raw files not found."}

    up = json.loads(up_path.read_text(encoding="utf-8"))
    st = json.loads(st_path.read_text(encoding="utf-8"))
    proteins = up["proteins"]
    edges = st["edges"]
    if not proteins or not edges:
        return {"skipped": "Empty UniProt/STRING download."}

    eng = ProteinIntelligenceEngine()
    ids = [p["protein_id"] for p in proteins]
    seqs = [p["sequence"] for p in proteins]
    embs = eng.extractor.embed_batch(seqs)
    edge_tuples = [(e["source_uniprot"], e["target_uniprot"], float(e["combined_score"])) for e in edges]
    data, graph, _ = build_ppi_graph(ids, embs, edge_tuples)

    seeds = [42, 7, 123]
    summary: dict[str, Any] = {}
    for arch in ("graphsage", "gat"):
        rocs, prs, briers, base_rocs, base_prs = [], [], [], [], []
        for s in seeds:
            out = train_and_evaluate_ppi(
                data, architecture=arch, hidden_dim=64, dropout=0.2, epochs=70, learning_rate=0.005, test_node_frac=0.25, seed=s
            )
            rocs.append(out["gnn_metrics"]["roc_auc"])
            prs.append(out["gnn_metrics"]["pr_auc"])
            briers.append(out["gnn_metrics"]["brier_score"])
            base_rocs.append(out["baseline_cosine_metrics"]["roc_auc"])
            base_prs.append(out["baseline_cosine_metrics"]["pr_auc"])
        summary[arch] = {
            "roc_auc_mean": round(float(np.mean(rocs)), 4),
            "roc_auc_std": round(float(np.std(rocs)), 4),
            "pr_auc_mean": round(float(np.mean(prs)), 4),
            "pr_auc_std": round(float(np.std(prs)), 4),
            "brier_mean": round(float(np.mean(briers)), 4),
            "per_seed_roc_auc": rocs,
        }
        if arch == "gat":
            summary["cosine_baseline"] = {
                "roc_auc_mean": round(float(np.mean(base_rocs)), 4),
                "roc_auc_std": round(float(np.std(base_rocs)), 4),
                "pr_auc_mean": round(float(np.mean(base_prs)), 4),
            }

    # Also evaluate transductive edge-disjoint link prediction (missing links in known interactome)
    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score
    from models.protein.ppi_gnn import GATPPI, GraphSAGEPPI

    all_pos = sorted({(min(int(u), int(v)), max(int(u), int(v))) for u, v in data.edge_index.t().tolist() if int(u) != int(v)})
    rng_t = np.random.default_rng(42)
    perm_t = rng_t.permutation(len(all_pos))
    n_te_p = max(10, len(all_pos) // 5)
    te_pos = [all_pos[i] for i in perm_t[:n_te_p]]
    tr_pos = [all_pos[i] for i in perm_t[n_te_p:]]
    pos_set = set(all_pos)
    neg_pool: list[tuple[int, int]] = []
    seen_neg: set[tuple[int, int]] = set()
    while len(neg_pool) < len(all_pos):
        u, v = int(rng_t.integers(data.x.size(0))), int(rng_t.integers(data.x.size(0)))
        if u != v:
            e = (min(u, v), max(u, v))
            if e not in pos_set and e not in seen_neg:
                seen_neg.add(e)
                neg_pool.append(e)
    tr_neg, te_neg = neg_pool[n_te_p:], neg_pool[:n_te_p]
    mp_t = torch.tensor([[u for u, v in tr_pos] + [v for u, v in tr_pos], [v for u, v in tr_pos] + [u for u, v in tr_pos]], dtype=torch.long)
    tr_l = torch.tensor([[u for u, v in tr_pos + tr_neg], [v for u, v in tr_pos + tr_neg]], dtype=torch.long)
    tr_y = torch.tensor([1.0] * len(tr_pos) + [0.0] * len(tr_neg))
    te_l = torch.tensor([[u for u, v in te_pos + te_neg], [v for u, v in te_pos + te_neg]], dtype=torch.long)
    te_y = np.array([1] * len(te_pos) + [0] * len(te_neg))
    transductive: dict[str, Any] = {}
    for t_name, t_cls in (("graphsage", GraphSAGEPPI), ("gat", GATPPI)):
        torch.manual_seed(42)
        m = t_cls(data.x.size(1), 64)
        opt = torch.optim.Adam(m.parameters(), lr=0.01)
        fn = torch.nn.BCEWithLogitsLoss()
        for _ in range(80):
            opt.zero_grad()
            fn(m(data.x, mp_t, tr_l), tr_y).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            sc = torch.sigmoid(m(data.x, mp_t, te_l)).numpy()
        transductive[t_name] = {
            "roc_auc": round(float(roc_auc_score(te_y, sc)), 4),
            "pr_auc": round(float(average_precision_score(te_y, sc)), 4),
        }

    # Verify full-length canonical oncogenic stability proxy checks
    by_gene = {p["gene_symbol"]: p for p in proteins}
    hotspot_checks = {}
    for gene, pos, alt in (("KRAS", 12, "D"), ("TP53", 175, "H"), ("BRAF", 600, "E")):
        if gene in by_gene:
            p = by_gene[gene]
            r = eng.run(
                EngineInput(
                    task="mutation_effect",
                    payload={"protein_id": p["protein_id"], "sequence": p["sequence"], "position": pos, "alt_aa": alt},
                )
            )
            hotspot_checks[f"{gene}_{r.results['ref_aa']}{pos}{alt}"] = {
                "uniprot_id": p["protein_id"],
                "seq_length": p["length"],
                "ddg_proxy_kcal_mol": r.results["ddg_proxy_kcal_mol"],
                "effect_class": r.results["effect_class"],
            }

    return {
        "source": "UniProtKB Swiss-Prot + STRING v12 (score >= 700, Homo sapiens)",
        "n_proteins": len(proteins),
        "n_graph_nodes": graph.number_of_nodes(),
        "n_unique_edges": graph.number_of_edges(),
        "split_strategy": "strict_node_disjoint_3seeds",
        "seeds": seeds,
        "models": summary,
        "transductive_edge_split": transductive,
        "hotspot_stability_proxy_checks": hotspot_checks,
    }


def benchmark_bigg_ecoli_core() -> dict[str, Any]:
    path = RAW_DIR / "bigg_e_coli_core.json"
    if not path.exists():
        return {"skipped": "BiGG e_coli_core file not found."}
    model = _load_bigg_model(path)
    wt = solve_fba(model)
    # Published aerobic glucose M9 growth rate in Orth et al. (2010) is ~0.8739 hr^-1
    published_opt = 0.8739

    # Sweep all single-gene knockouts!
    genes = model.genes
    essential: list[str] = []
    partial_defect: list[tuple[str, float]] = []
    neutral_count = 0
    for g in genes:
        res = compare_knockout(model, [g])
        if res["essential_under_model"]:
            essential.append(g)
        elif res["relative_fitness"] < 0.99:
            partial_defect.append((g, res["relative_fitness"]))
        else:
            neutral_count += 1

    # FVA on key metabolic flux junctions
    key_rxns = [r for r in ("PFK", "PYK", "PDH", "CS", "LDH_D", "ATPM", model.objective_reaction_id) if any(x.reaction_id == r for x in model.reactions)]
    fva = flux_variability_analysis(model, fraction_of_optimum=0.95, reaction_ids=key_rxns)

    # Anaerobic simulation check (set EX_o2_e lower bound to 0)
    anaer = solve_fba(model, bound_overrides={"EX_o2_e": (0.0, 1000.0)})
    return {
        "source": "BiGG Models e_coli_core (Orth et al., 2010)",
        "n_reactions": len(model.reactions),
        "n_metabolites": len(model.metabolites),
        "n_genes": len(genes),
        "objective_reaction": model.objective_reaction_id,
        "wt_fba_status": wt["status"],
        "wt_optimal_growth_rate": wt["objective_value"],
        "published_reference_growth_rate": published_opt,
        "abs_error_vs_published": round(abs(wt["objective_value"] - published_opt), 6),
        "mass_balance_max_residual": wt["mass_balance_max_residual"],
        "anaerobic_growth_rate": anaer["objective_value"],
        "anaerobic_ethanol_flux": anaer["fluxes"].get("EX_etoh_e", 0.0),
        "anaerobic_lactate_flux": anaer["fluxes"].get("EX_lac__D_e", 0.0),
        "single_gene_ko_screen": {
            "n_genes_screened": len(genes),
            "n_essential": len(essential),
            "essential_genes": essential,
        "essential_gene_symbols": {
            g: next((x.get("name", g) for x in json.loads(path.read_text(encoding="utf-8")).get("genes", []) if x["id"].upper() == g), g)
            for g in essential
        },
            "n_partial_defect": len(partial_defect),
            "partial_defect_examples": partial_defect[:10],
            "n_neutral": neutral_count,
        },
        "fva_95pct_optimum": fva,
    }


def benchmark_ensembl_and_clinvar() -> dict[str, Any]:
    out: dict[str, Any] = {}
    ens_path = RAW_DIR / "ensembl_human_cds.json"
    if ens_path.exists():
        ens = json.loads(ens_path.read_text(encoding="utf-8"))
        txs = ens.get("transcripts", {})
        verified_hotspots: dict[str, Any] = {}
        for gene, pos, ref, alt, expected_p in (
            ("KRAS", 35, "G", "A", "p.G12D"),
            ("TP53", 524, "G", "A", "p.R175H"),
            ("BRAF", 1799, "T", "A", "p.V600E"),
        ):
            if gene in txs:
                try:
                    ann = apply_cds_mutation(txs[gene]["cds"], pos, ref, alt)
                    verified_hotspots[gene] = {
                        "transcript_id": txs[gene]["transcript_id"],
                        "cds_length": txs[gene]["cds_length"],
                        "hgvs_c": ann["hgvs_c"],
                        "hgvs_p": ann["hgvs_p"],
                        "matches_expected": ann["hgvs_p"] == expected_p,
                        "grantham_distance": ann["grantham_distance"],
                        "consequence": ann["consequence"],
                    }
                except Exception as exc:
                    verified_hotspots[gene] = {"error": str(exc)}

        orths = ens.get("tp53_orthologs_300bp", {})
        phylo = {}
        if len(orths) >= 3:
            names = sorted(orths.keys())
            seqs = [orths[n] for n in names]
            cons = shannon_conservation(seqs)
            dm = pairwise_k2p_matrix(names, seqs)
            tree = upgma_newick(dm["names"], dm["matrix"])
            phylo = {
                "species": names,
                "mean_shannon_conservation": cons["mean_conservation"],
                "k2p_distance_matrix": dm,
                "upgma_newick": tree,
            }
        out["ensembl_grch38"] = {
            "n_transcripts": len(txs),
            "verified_full_cds_hotspots": verified_hotspots,
            "tp53_vertebrate_phylogeny": phylo,
        }

    cv_path = RAW_DIR / "clinvar_variants_sample.json"
    if cv_path.exists():
        cv = json.loads(cv_path.read_text(encoding="utf-8"))
        variants = cv.get("variants", [])
        # Build binary dataset: Pathogenic/Likely pathogenic (1) vs Benign/Likely benign (0)
        # Note: strictly labeled as ClinVar clinical significance benchmark, distinct from functional assays
        X_rows, y_rows, groups = [], [], []
        aa_3to1 = {
            "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E",
            "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F",
            "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V", "Ter": "*",
        }
        p_re = re.compile(r"\(p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|=)\)")
        for v in variants:
            sig = v["clinical_significance"].lower()
            if "pathogenic" in sig and "conflict" not in sig:
                label = 1
            elif "benign" in sig and "conflict" not in sig:
                label = 0
            else:
                continue
            mc = " ".join(v.get("molecular_consequences", [])).lower()
            is_missense = 1.0 if "missense" in mc else 0.0
            is_nonsense = 1.0 if "nonsense" in mc or "stop" in mc else 0.0
            is_syn = 1.0 if "synonymous" in mc else 0.0
            is_splice = 1.0 if "splice" in mc else 0.0
            m = p_re.search(v.get("title", ""))
            gdist = 0.0
            rel_pos = 0.5
            if m:
                a1 = aa_3to1.get(m.group(1), "")
                pos = int(m.group(2))
                a2 = a1 if m.group(3) == "=" else aa_3to1.get(m.group(3), "")
                if a1 and a2:
                    gdist = grantham_distance(a1, a2) / 215.0
                rel_pos = min(pos / 1000.0, 1.0)
            X_rows.append([is_missense, gdist, is_nonsense, is_syn, is_splice])
            y_rows.append(label)
            groups.append(v["gene"])

        if len(y_rows) >= 20 and len(set(y_rows)) == 2:
            clf = VariantImpactClassifier(seed=42)
            rep = clf.fit_evaluate(np.asarray(X_rows, dtype=np.float64), np.asarray(y_rows, dtype=np.int32), groups=np.asarray(groups))
            out["clinvar_benchmark"] = {
                "n_usable_variants": len(y_rows),
                "n_pathogenic": int(sum(y_rows)),
                "n_benign": int(len(y_rows) - sum(y_rows)),
                "genes": sorted(set(groups)),
                "split_strategy": "gene_grouped",
                "metrics": rep,
                "caveat": "Evaluates ClinVar clinical significance labels (NOT general biochemical impact).",
            }
        else:
            out["clinvar_benchmark"] = {"n_usable_variants": len(y_rows), "n_classes": len(set(y_rows)), "skipped": "Insufficient balanced classes in sample."}
    return out


def benchmark_real_pbmc() -> dict[str, Any]:
    """Benchmark Engine 03 GRN & Engine 04 multi-view fusion on local 10x PBMC h5ad if present."""
    try:
        import importlib.util
        import anndata as ad

        spec = importlib.util.find_spec("scanpy")
        if not spec or not spec.origin:
            return {"skipped": "scanpy package path not found."}
        bundled = Path(spec.origin).parent / "datasets" / "pbmc68k_reduced.h5ad"
        if not bundled.exists():
            return {"skipped": "Bundled pbmc68k_reduced.h5ad not found locally."}
        adata = ad.read_h5ad(bundled)
    except Exception as exc:
        return {"skipped": f"pbmc68k_reduced unavailable offline: {exc}"}

    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    genes = list(adata.var_names)
    # 1. Engine 03 real-data GRN inference on top 25 most variable genes
    vars_ = np.var(X, axis=0)
    top_idx = np.argsort(-vars_)[:25]
    grn = analyze_expression_and_grn(X[:, top_idx], [genes[int(i)] for i in top_idx], n_pcs=6, top_edges=10)

    # 2. Engine 04 split-gene multi-view representation benchmark (real cells, real subtype labels)
    sub_n = min(300, X.shape[0])
    Xs = X[:sub_n, np.argsort(-vars_)[:120]]
    sids = [f"CELL_{i:03d}" for i in range(sub_n)]
    label_col = "bulk_labels" if "bulk_labels" in adata.obs.columns else None
    labels = adata.obs[label_col].astype("category").cat.codes.values[:sub_n].tolist() if label_col else None
    mo_payload: dict[str, Any] = {
        "sample_ids_by_modality": {"gene_panel_a": sids, "gene_panel_b": sids, "gene_panel_c": sids},
        "matrices": {
            "gene_panel_a": Xs[:, :40],
            "gene_panel_b": Xs[:, 40:80],
            "gene_panel_c": Xs[:, 80:120],
        },
        "epochs": 60,
        "latent_dim": 8,
    }
    if labels is not None:
        mo_payload["labels"] = labels
    mo_out = MultiOmicsEngine().run(EngineInput(task="integrate", payload=mo_payload, seed=42))
    return {
        "source": "10x Genomics Human PBMC (scanpy.datasets.pbmc68k_reduced)",
        "full_shape": [int(adata.n_obs), int(adata.n_vars)],
        "note": "Multi-view split of real scRNA-seq genes across 3 panels serves as a real-cell representation proxy (not separate assay modalities).",
        "grn_top_25_hvg": {
            "pca_explained_variance_ratio": grn["pca_explained_variance_ratio"],
            "top_edges": grn["top_grn_edges"][:6],
        },
        "multi_view_poe_vae": mo_out.results["poe_vae"],
        "multi_view_contrastive_retrieval": mo_out.results["contrastive_retrieval"],
        "multi_view_baselines": mo_out.results["baselines"],
    }


def register_real_datasets() -> None:
    dreg = DatasetRegistry(ROOT / "data" / "registry" / "datasets.json")
    entries = [
        ("uniprot_human_signaling_v1", "UniProtKB Swiss-Prot Human Signaling Panel", "proteome", "https://rest.uniprot.org", "CC BY 4.0", RAW_DIR / "uniprot_human_signaling.json"),
        ("string_human_ppi_700_v12", "STRING v12 Human PPI Network (score >= 700)", "proteome", "https://string-db.org", "CC BY 4.0", RAW_DIR / "string_human_ppi_700.json"),
        ("bigg_e_coli_core_v1", "BiGG Models E. coli Core (Orth et al., 2010)", "cell", "http://bigg.ucsd.edu/models/e_coli_core", "BiGG Open Academic", RAW_DIR / "bigg_e_coli_core.json"),
        ("ensembl_human_cds_grch38", "Ensembl GRCh38 Canonical CDS & TP53 Orthologs", "genome", "https://rest.ensembl.org", "Apache-2.0 / Open", RAW_DIR / "ensembl_human_cds.json"),
        ("ncbi_clinvar_sample_v1", "NCBI ClinVar Variant Sample (5 cancer genes)", "genome", "https://www.ncbi.nlm.nih.gov/clinvar/", "Public Domain", RAW_DIR / "clinvar_variants_sample.json"),
    ]
    for did, name, scale, src, lic, path in entries:
        if path.exists():
            dreg.register(
                DatasetMetadata(
                    dataset_id=did,
                    name=name,
                    version="1.0",
                    source=src,
                    license=lic,
                    scale=scale,
                    format="json",
                    path=str(path),
                    is_synthetic_or_fixture=False,
                    tags=["real_world", "benchmark"],
                )
            )


def main() -> None:
    register_real_datasets()
    results = {
        "benchmark_type": "real_world_public_datasets",
        "engine_02_protein_uniprot_string": benchmark_uniprot_string(),
        "engine_03_cellular_bigg_ecoli_core": benchmark_bigg_ecoli_core(),
        "engine_01_genome_ensembl_clinvar": benchmark_ensembl_and_clinvar(),
        "engine_03_04_real_pbmc_scrna": benchmark_real_pbmc(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
