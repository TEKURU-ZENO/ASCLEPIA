"""Multi-Modal VAE (Product-of-Experts) and Contrastive InfoNCE Encoder in PyTorch."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiModalVAE(nn.Module):
    """Product-of-Experts Multi-Modal Variational Autoencoder with missing-modality masking."""

    def __init__(self, modality_dims: dict[str, int], hidden_dim: int = 64, latent_dim: int = 16) -> None:
        super().__init__()
        self.modalities = sorted(modality_dims.keys())
        self.latent_dim = latent_dim
        self.encoders = nn.ModuleDict()
        self.decoders = nn.ModuleDict()
        for m in self.modalities:
            d = modality_dims[m]
            self.encoders[m] = nn.Sequential(
                nn.Linear(d, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, latent_dim * 2),
            )
            self.decoders[m] = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, d),
            )

    def encode_poe(
        self,
        xs: dict[str, torch.Tensor],
        masks: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = next(iter(xs.values())).size(0)
        device = next(iter(xs.values())).device
        # Standard Normal prior N(0, I) -> precision = 1, precision*mu = 0
        precision = torch.ones((batch, self.latent_dim), device=device)
        prec_mu = torch.zeros((batch, self.latent_dim), device=device)
        for m in self.modalities:
            if m not in xs:
                continue
            stats = self.encoders[m](xs[m])
            mu, logvar = stats.chunk(2, dim=-1)
            logvar = torch.clamp(logvar, -6.0, 4.0)
            mod_prec = torch.exp(-logvar)
            if masks is not None and m in masks:
                w = masks[m].view(batch, 1)
                mod_prec = mod_prec * w
            precision = precision + mod_prec
            prec_mu = prec_mu + mod_prec * mu
        poe_var = 1.0 / precision
        poe_mu = prec_mu * poe_var
        return poe_mu, torch.log(poe_var + 1e-8)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + std * torch.randn_like(std)
        return mu

    def forward(
        self,
        xs: dict[str, torch.Tensor],
        masks: dict[str, torch.Tensor] | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode_poe(xs, masks)
        z = self.reparameterize(mu, logvar)
        recons = {m: self.decoders[m](z) for m in self.modalities if m in xs}
        return recons, z, mu, logvar


class ContrastiveMultiOmicsEncoder(nn.Module):
    """Aligns paired biological modalities into a shared L2-normalized latent space via InfoNCE."""

    def __init__(self, modality_dims: dict[str, int], hidden_dim: int = 64, latent_dim: int = 16) -> None:
        super().__init__()
        self.modalities = sorted(modality_dims.keys())
        self.projectors = nn.ModuleDict()
        for m in self.modalities:
            self.projectors[m] = nn.Sequential(
                nn.Linear(modality_dims[m], hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, latent_dim),
            )

    def encode(self, xs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {m: F.normalize(self.projectors[m](xs[m]), dim=-1) for m in self.modalities if m in xs}

    def contrastive_loss(
        self, zs: dict[str, torch.Tensor], temperature: float = 0.2
    ) -> torch.Tensor:
        mods = [m for m in self.modalities if m in zs]
        total = torch.tensor(0.0, device=next(iter(zs.values())).device)
        n_pairs = 0
        for i in range(len(mods)):
            for j in range(i + 1, len(mods)):
                zi, zj = zs[mods[i]], zs[mods[j]]
                logits = (zi @ zj.T) / temperature
                labels = torch.arange(zi.size(0), device=zi.device)
                total = total + 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
                n_pairs += 1
        return total / max(n_pairs, 1)
