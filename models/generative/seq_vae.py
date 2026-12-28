"""Compact PyTorch Protein Sequence VAE for reproducible offline generative baselines."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_ALPHABET)}


def encode_sequence_onehot(seq: str, max_len: int) -> torch.Tensor:
    mat = torch.zeros((max_len, 20), dtype=torch.float32)
    for i, ch in enumerate(seq.upper()[:max_len]):
        if ch in AA_TO_IDX:
            mat[i, AA_TO_IDX[ch]] = 1.0
    return mat.flatten()


def decode_logits_to_sequence(logits: torch.Tensor, length: int) -> str:
    probs = logits.view(-1, 20)[:length]
    idx = probs.argmax(dim=-1).tolist()
    return "".join(AA_ALPHABET[int(i)] for i in idx)


class ProteinSequenceVAE(nn.Module):
    """Fixed-length one-hot Variational Autoencoder baseline for peptide/protein sequence design."""

    def __init__(self, seq_len: int, hidden_dim: int = 64, latent_dim: int = 16) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.input_dim = seq_len * 20
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(nn.Linear(self.input_dim, hidden_dim), nn.ReLU())
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.input_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = torch.clamp(self.fc_logvar(h), -6.0, 4.0)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
        logits = self.decoder(z)
        return logits, mu, logvar

    def sample(self, n_samples: int = 5, temperature: float = 0.9, seed: int = 42) -> list[str]:
        gen = torch.Generator().manual_seed(seed)
        self.eval()
        with torch.no_grad():
            z = torch.randn((n_samples, self.latent_dim), generator=gen)
            logits = self.decoder(z).view(n_samples, self.seq_len, 20) / max(temperature, 1e-3)
            probs = F.softmax(logits, dim=-1)
            seqs: list[str] = []
            for i in range(n_samples):
                chars = []
                for pos in range(self.seq_len):
                    idx = int(torch.multinomial(probs[i, pos], 1, generator=gen).item())
                    chars.append(AA_ALPHABET[idx])
                seqs.append("".join(chars))
            return seqs
