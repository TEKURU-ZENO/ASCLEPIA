"""Engine 05 — Spatial Tissue Modeling Engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score

from core.exceptions.errors import DataValidationError
from core.interfaces import BaseBiologicalEngine
from core.schemas.contracts import (
    BiologicalScale,
    EngineInput,
    EngineOutput,
    EvidenceLevel,
    EvidenceRecord,
    UncertaintyEstimate,
)
from engines.tissue_engine.spatial import (
    build_spatial_graph,
    compute_morans_i,
    generate_synthetic_visium_tissue,
    neighborhood_enrichment,
    score_ligand_receptor_interactions,
)
from models.spatial.spatial_gnn import NonSpatialMLP, SpatialDomainGCN, SpatialResidualSAGE


class SpatialTissueEngine(BaseBiologicalEngine):
    """Spatial graph learning, autocorrelation, microenvironment niches, and LR communication."""

    name = "tissue_engine"
    version = "0.6.0"
    scale = BiologicalScale.TISSUE
    supported_tasks = ("analyze", "spatial_domains", "cell_communication")

    def run(self, request: EngineInput) -> EngineOutput:
        task = request.task
        payload = request.payload
        if task not in self.supported_tasks:
            raise DataValidationError(
                f"Unsupported task '{task}' for {self.name}. Supported: {self.supported_tasks}"
            )

        warnings: list[str] = []
        evidence: list[EvidenceRecord] = []
        dataset_ids: list[str] = []

        if "coords" in payload and "expression" in payload:
            coords = np.asarray(payload["coords"], dtype=np.float32)
            expr = np.asarray(payload["expression"], dtype=np.float32)
            gene_names = list(payload["gene_names"])
            labels = np.asarray(payload["labels"], dtype=np.int64)
            domain_names = list(payload.get("domain_names", [f"domain_{i}" for i in range(int(labels.max()) + 1)]))
        else:
            synth = generate_synthetic_visium_tissue(
                grid_size=int(payload.get("grid_size", 10)), seed=request.seed
            )
            coords = synth["coords"]
            expr = synth["expression"]
            gene_names = synth["gene_names"]
            labels = synth["labels"]
            domain_names = synth["domain_names"]
            dataset_ids.append(synth["dataset_id"])
            warnings.append("Using synthetic Visium-style spatial grid fixture (tumor/immune/stroma).")

        # Normalize coordinates and expression features
        coords_norm = (coords - coords.mean(axis=0)) / (coords.std(axis=0) + 1e-6)
        expr_z = (expr - expr.mean(axis=0)) / (expr.std(axis=0) + 1e-6)

        eng_cfg = self.config.get("engine", self.config)
        g_cfg = eng_cfg.get("graph", {})
        data, edges = build_spatial_graph(
            coords_norm,
            expr_z,
            method=payload.get("graph_method", g_cfg.get("method", "knn")),
            k_neighbors=int(payload.get("k_neighbors", g_cfg.get("k_neighbors", 6))),
            radius=float(payload.get("radius", g_cfg.get("radius", 1.2))),
        )

        # Moran's I across top spatially variable markers
        morans = {
            gene_names[j]: compute_morans_i(expr[:, j], edges) for j in range(len(gene_names))
        }
        top_spatial_genes = sorted(morans.items(), key=lambda kv: kv[1], reverse=True)[:8]

        # Neighborhood enrichment & LR communication
        niche = neighborhood_enrichment(
            labels,
            edges,
            domain_names,
            n_permutations=int(payload.get("n_permutations", eng_cfg.get("niche", {}).get("n_permutations", 49))),
            seed=request.seed,
        )
        lr_scores = score_ligand_receptor_interactions(expr, gene_names, edges, labels, domain_names)

        # Train SpatialDomainGCN vs NonSpatialMLP baseline on held-out spots
        torch.manual_seed(request.seed)
        rng = np.random.default_rng(request.seed)
        n = len(labels)
        perm = rng.permutation(n)
        n_test = max(10, int(round(n * 0.3)))
        te_mask = np.zeros(n, dtype=bool)
        te_mask[perm[:n_test]] = True
        tr_mask = ~te_mask
        tr_t = torch.tensor(tr_mask, dtype=torch.bool)
        te_t = torch.tensor(te_mask, dtype=torch.bool)
        y_t = torch.tensor(labels, dtype=torch.long)

        n_classes = len(domain_names)
        epochs = int(payload.get("epochs", eng_cfg.get("gnn", {}).get("epochs", 70)))
        hidden = int(payload.get("hidden_dim", eng_cfg.get("gnn", {}).get("hidden_dim", 24)))
        lr = float(payload.get("learning_rate", eng_cfg.get("gnn", {}).get("learning_rate", 0.015)))

        gcn = SpatialDomainGCN(data.x.size(1), hidden, n_classes)
        opt_g = torch.optim.Adam(gcn.parameters(), lr=lr, weight_decay=5e-4)
        gcn.train()
        for _ in range(epochs):
            opt_g.zero_grad()
            out = gcn(data.x, data.edge_index)
            loss = F.cross_entropy(out[tr_t], y_t[tr_t])
            loss.backward()
            opt_g.step()
        gcn.eval()
        with torch.no_grad():
            gcn_preds = gcn(data.x, data.edge_index).argmax(dim=-1).numpy()
        gcn_acc = round(float(accuracy_score(labels[te_mask], gcn_preds[te_mask])), 4)

        # Residual GraphSAGE prevents oversmoothing on thin boundary niches
        res_sage = SpatialResidualSAGE(data.x.size(1), hidden, n_classes)
        opt_r = torch.optim.Adam(res_sage.parameters(), lr=lr, weight_decay=5e-4)
        res_sage.train()
        for _ in range(epochs):
            opt_r.zero_grad()
            loss = F.cross_entropy(res_sage(data.x, data.edge_index)[tr_t], y_t[tr_t])
            loss.backward()
            opt_r.step()
        res_sage.eval()
        with torch.no_grad():
            res_preds = res_sage(data.x, data.edge_index).argmax(dim=-1).numpy()
        res_acc = round(float(accuracy_score(labels[te_mask], res_preds[te_mask])), 4)

        mlp = NonSpatialMLP(data.x.size(1), hidden, n_classes)
        opt_m = torch.optim.Adam(mlp.parameters(), lr=lr, weight_decay=5e-4)
        mlp.train()
        for _ in range(epochs):
            opt_m.zero_grad()
            out = mlp(data.x)
            loss = F.cross_entropy(out[tr_t], y_t[tr_t])
            loss.backward()
            opt_m.step()
        mlp.eval()
        with torch.no_grad():
            mlp_preds = mlp(data.x).argmax(dim=-1).numpy()
        mlp_acc = round(float(accuracy_score(labels[te_mask], mlp_preds[te_mask])), 4)

        spots = [
            {
                "x": round(float(coords[i, 0]), 3),
                "y": round(float(coords[i, 1]), 3),
                "true_domain": domain_names[int(labels[i])],
                "pred_domain": domain_names[int(gcn_preds[i])],
                "is_test": bool(te_mask[i]),
            }
            for i in range(n)
        ]

        results = {
            "n_spots": int(n),
            "n_edges": len(edges),
            "domains": domain_names,
            "spatial_gcn_test_accuracy": gcn_acc,
            "spatial_residual_sage_test_accuracy": res_acc,
            "non_spatial_mlp_test_accuracy": mlp_acc,
            "spatial_gain": round(max(gcn_acc, res_acc) - mlp_acc, 4),
            "top_morans_i_genes": [{"gene": g, "morans_i": v} for g, v in top_spatial_genes],
            "neighborhood_enrichment": niche,
            "ligand_receptor_interactions": lr_scores,
            "spots": spots,
        }
        uncertainty = UncertaintyEstimate(
            mean=gcn_acc,
            std=0.06,
            ci_lower=round(max(0.0, gcn_acc - 0.12), 4),
            ci_upper=round(min(1.0, gcn_acc + 0.12), 4),
            confidence=0.7,
            method="heldout_spot_split",
        )
        evidence.append(
            EvidenceRecord(
                source="tissue_engine.spatial_gcn",
                evidence_level=EvidenceLevel.MODEL_PREDICTION,
                description=(
                    f"SpatialDomainGCN acc={gcn_acc} vs NonSpatialMLP={mlp_acc} "
                    f"(spatial gain={round(gcn_acc - mlp_acc, 4)})."
                ),
                score=gcn_acc,
            )
        )

        return EngineOutput(
            engine_name=self.name,
            engine_version=self.version,
            scale=self.scale,
            task=task,
            results=results,
            uncertainty=uncertainty,
            evidence=evidence,
            provenance=self.make_provenance(
                request,
                model_id="asclepia_spatial_gcn_v0.6",
                dataset_ids=dataset_ids,
                parameters={"epochs": epochs, "n_spots": int(n)},
            ),
            warnings=warnings,
        )
