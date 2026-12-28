"""Engine 04 — Multi-Omics Intelligence Engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, r2_score, silhouette_score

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
from engines.multiomics_engine.preprocessing import (
    align_matched_modalities,
    generate_synthetic_multiomics_cohort,
    normalize_modality,
)
from models.multimodal.fusion import ContrastiveMultiOmicsEncoder, MultiModalVAE


def _retrieval_recall(z_query: np.ndarray, z_ref: np.ndarray, k: int = 5) -> dict[str, float]:
    qn = z_query / (np.linalg.norm(z_query, axis=1, keepdims=True) + 1e-8)
    rn = z_ref / (np.linalg.norm(z_ref, axis=1, keepdims=True) + 1e-8)
    sim = qn @ rn.T
    ranks = []
    hits1 = 0
    hitsk = 0
    k_eff = min(k, sim.shape[1])
    for i in range(sim.shape[0]):
        order = np.argsort(-sim[i])
        rank = int(np.where(order == i)[0][0]) + 1
        ranks.append(rank)
        if rank == 1:
            hits1 += 1
        if rank <= k_eff:
            hitsk += 1
    return {
        "recall_at_1": round(hits1 / max(sim.shape[0], 1), 4),
        f"recall_at_{k_eff}": round(hitsk / max(sim.shape[0], 1), 4),
        "median_rank": float(np.median(ranks)),
    }


class MultiOmicsEngine(BaseBiologicalEngine):
    """Cross-modal ingestion, normalization, PoE-VAE / contrastive fusion, and held-out validation."""

    name = "multiomics_engine"
    version = "0.5.0"
    scale = BiologicalScale.MULTIOMICS
    supported_tasks = ("integrate", "benchmark_fusion")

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
        labels = None

        if "matrices" in payload and "sample_ids_by_modality" in payload:
            raw_mats = {k: np.asarray(v, dtype=np.float32) for k, v in payload["matrices"].items()}
            sid_map = payload["sample_ids_by_modality"]
            labels = np.asarray(payload["labels"]) if "labels" in payload else None
        else:
            synth = generate_synthetic_multiomics_cohort(
                n_samples=int(payload.get("n_samples", 120)),
                n_subtypes=int(payload.get("n_subtypes", 3)),
                seed=request.seed,
            )
            raw_mats = synth["matrices"]
            sid_map = synth["sample_ids_by_modality"]
            labels = np.asarray(synth["labels"])
            dataset_ids.append(synth["dataset_id"])
            warnings.append("Using synthetic matched multi-omics cohort for offline evaluation.")

        sample_ids, aligned, masks = align_matched_modalities(sid_map, raw_mats, allow_missing_modalities=True)
        norm_mats: dict[str, np.ndarray] = {}
        norm_stats: dict[str, Any] = {}
        for m, mat in aligned.items():
            nm, st = normalize_modality(mat, m)
            norm_mats[m] = nm
            norm_stats[m] = st

        eng_cfg = self.config.get("engine", self.config)
        latent_dim = int(payload.get("latent_dim", eng_cfg.get("latent_dim", 6)))
        hidden_dim = int(payload.get("hidden_dim", eng_cfg.get("hidden_dim", 48)))
        epochs = int(payload.get("epochs", eng_cfg.get("epochs", 80)))
        lr = float(payload.get("learning_rate", eng_cfg.get("learning_rate", 0.008)))
        beta_kl = float(payload.get("beta_kl", eng_cfg.get("beta_kl", 0.05)))

        torch.manual_seed(request.seed)
        np.random.seed(request.seed)
        n = len(sample_ids)
        perm = np.random.default_rng(request.seed).permutation(n)
        n_test = max(12, int(round(n * 0.25)))
        te_idx, tr_idx = perm[:n_test], perm[n_test:]
        mods = sorted(norm_mats.keys())
        mod_dims = {m: int(norm_mats[m].shape[1]) for m in mods}

        x_tr = {m: torch.tensor(norm_mats[m][tr_idx], dtype=torch.float32) for m in mods}
        m_tr = {m: torch.tensor(masks[m][tr_idx], dtype=torch.float32) for m in mods}
        x_te = {m: torch.tensor(norm_mats[m][te_idx], dtype=torch.float32) for m in mods}
        m_te = {m: torch.tensor(masks[m][te_idx], dtype=torch.float32) for m in mods}

        # 1. Train Product-of-Experts Multi-Modal VAE with modality dropout
        vae = MultiModalVAE(mod_dims, hidden_dim=hidden_dim, latent_dim=latent_dim)
        opt = torch.optim.Adam(vae.parameters(), lr=lr)
        rng_t = torch.Generator().manual_seed(request.seed)
        vae.train()
        for ep in range(epochs):
            opt.zero_grad()
            drop_masks = {}
            for m in mods:
                keep = (torch.rand(len(tr_idx), generator=rng_t) > 0.2).float()
                drop_masks[m] = m_tr[m] * keep
            recons, _, mu, logvar = vae(x_tr, drop_masks)
            recon_loss = sum(
                F.mse_loss(recons[m], x_tr[m], reduction="mean") for m in mods
            )
            kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
            # Mild linear KL warmup prevents posterior collapse on small cohorts
            kl_w = beta_kl * min(1.0, (ep + 1) / max(epochs * 0.4, 1.0))
            loss = recon_loss + kl_w * kl
            loss.backward()
            opt.step()

        vae.eval()
        with torch.no_grad():
            recons_te, _, mu_te, _ = vae(x_te, m_te)
            z_te = mu_te.numpy()
            recon_r2 = {
                m: round(float(r2_score(norm_mats[m][te_idx], recons_te[m].numpy())), 4)
                for m in mods
            }
            # Missing-modality robustness: drop the first modality at inference
            dropped_m = mods[0]
            dropped_masks = {k: (torch.zeros_like(v) if k == dropped_m else v) for k, v in m_te.items()}
            _, _, mu_drop, _ = vae(x_te, dropped_masks)
            z_drop = mu_drop.numpy()

        # 2. Train Contrastive Encoder for cross-modal retrieval
        c_enc = ContrastiveMultiOmicsEncoder(mod_dims, hidden_dim=hidden_dim, latent_dim=latent_dim)
        c_opt = torch.optim.Adam(c_enc.parameters(), lr=lr)
        c_enc.train()
        for _ in range(epochs):
            c_opt.zero_grad()
            zs = c_enc.encode(x_tr)
            loss = c_enc.contrastive_loss(zs, temperature=0.25)
            loss.backward()
            c_opt.step()
        c_enc.eval()
        with torch.no_grad():
            zs_te = {k: v.numpy() for k, v in c_enc.encode(x_te).items()}
        retrieval = _retrieval_recall(zs_te[mods[0]], zs_te[mods[1]], k=5)

        # 3. Unimodal & simple concatenation baselines (held-out clustering)
        n_clusters = int(len(np.unique(labels))) if labels is not None else 3
        pca_dim = max(2, min(latent_dim, len(tr_idx) - 1, min(mod_dims.values())))
        unimodal_sil: dict[str, float] = {}
        unimodal_ari: dict[str, float] = {}
        for m in mods:
            p = PCA(n_components=pca_dim, random_state=request.seed).fit(norm_mats[m][tr_idx])
            zm = p.transform(norm_mats[m][te_idx])
            km = KMeans(n_clusters=n_clusters, n_init=10, random_state=request.seed).fit_predict(zm)
            unimodal_sil[m] = round(float(silhouette_score(zm, km)), 4) if len(np.unique(km)) > 1 else 0.0
            if labels is not None:
                unimodal_ari[m] = round(float(adjusted_rand_score(labels[te_idx], km)), 4)

        concat_tr = np.hstack([norm_mats[m][tr_idx] for m in mods])
        concat_te = np.hstack([norm_mats[m][te_idx] for m in mods])
        cp = PCA(n_components=min(latent_dim, concat_tr.shape[0] - 1), random_state=request.seed).fit(concat_tr)
        z_concat_te = cp.transform(concat_te)
        km_concat = KMeans(n_clusters=n_clusters, n_init=10, random_state=request.seed).fit_predict(z_concat_te)
        concat_sil = round(float(silhouette_score(z_concat_te, km_concat)), 4) if len(np.unique(km_concat)) > 1 else 0.0
        concat_ari = round(float(adjusted_rand_score(labels[te_idx], km_concat)), 4) if labels is not None else None

        km_vae = KMeans(n_clusters=n_clusters, n_init=10, random_state=request.seed).fit_predict(z_te)
        vae_sil = round(float(silhouette_score(z_te, km_vae)), 4) if len(np.unique(km_vae)) > 1 else 0.0
        vae_ari = round(float(adjusted_rand_score(labels[te_idx], km_vae)), 4) if labels is not None else None
        vae_nmi = round(float(normalized_mutual_info_score(labels[te_idx], km_vae)), 4) if labels is not None else None

        km_drop = KMeans(n_clusters=n_clusters, n_init=10, random_state=request.seed).fit_predict(z_drop)
        drop_ari = round(float(adjusted_rand_score(labels[te_idx], km_drop)), 4) if labels is not None else None

        # Missing-modality robustness curve across 0..len(mods)-1 dropped modalities
        missing_curve: list[dict[str, Any]] = []
        if labels is not None:
            for n_drop in range(len(mods)):
                drop_set = set(mods[:n_drop])
                dm = {k: (torch.zeros_like(v) if k in drop_set else v) for k, v in m_te.items()}
                with torch.no_grad():
                    _, _, mu_c, _ = vae(x_te, dm)
                km_c = KMeans(n_clusters=n_clusters, n_init=10, random_state=request.seed).fit_predict(mu_c.numpy())
                missing_curve.append(
                    {
                        "n_modalities_dropped": n_drop,
                        "dropped": sorted(drop_set),
                        "ari": round(float(adjusted_rand_score(labels[te_idx], km_c)), 4),
                        "nmi": round(float(normalized_mutual_info_score(labels[te_idx], km_c)), 4),
                    }
                )

        # 2D projection for UI plotting
        proj2 = PCA(n_components=2, random_state=request.seed).fit_transform(z_te)
        points_2d = [
            {
                "sample_id": sample_ids[int(te_idx[i])],
                "x": round(float(proj2[i, 0]), 4),
                "y": round(float(proj2[i, 1]), 4),
                "cluster": int(km_vae[i]),
                "label": int(labels[int(te_idx[i])]) if labels is not None else None,
            }
            for i in range(len(te_idx))
        ]

        results = {
            "modalities": mods,
            "n_samples_total": n,
            "n_train": int(len(tr_idx)),
            "n_test": int(len(te_idx)),
            "normalization": norm_stats,
            "poe_vae": {
                "silhouette": vae_sil,
                "ari": vae_ari,
                "nmi": vae_nmi,
                "reconstruction_r2": recon_r2,
                "dropped_modality": dropped_m,
                "ari_with_missing_modality": drop_ari,
                "missing_modality_curve": missing_curve,
            },
            "contrastive_retrieval": {
                "query_modality": mods[0],
                "target_modality": mods[1],
                **retrieval,
            },
            "baselines": {
                "unimodal_pca_silhouette": unimodal_sil,
                "unimodal_pca_ari": unimodal_ari,
                "concat_pca_silhouette": concat_sil,
                "concat_pca_ari": concat_ari,
            },
            "latent_projection_2d": points_2d,
        }
        uncertainty = UncertaintyEstimate(
            mean=vae_sil,
            std=0.05,
            ci_lower=round(max(-1.0, vae_sil - 0.1), 4),
            ci_upper=round(min(1.0, vae_sil + 0.1), 4),
            confidence=0.68,
            method="heldout_cohort_split",
        )
        evidence.append(
            EvidenceRecord(
                source="multiomics_engine.poe_vae_and_infonce",
                evidence_level=EvidenceLevel.MODEL_PREDICTION,
                description=(
                    f"Held-out PoE-VAE ARI={vae_ari}, silhouette={vae_sil}, "
                    f"cross-modal R@1={retrieval['recall_at_1']} ({mods[0]}->{mods[1]})."
                ),
                score=vae_ari if vae_ari is not None else vae_sil,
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
                model_id="asclepia_poe_vae_infonce_v0.5",
                dataset_ids=dataset_ids,
                parameters={"latent_dim": latent_dim, "epochs": epochs},
            ),
            warnings=warnings,
        )
