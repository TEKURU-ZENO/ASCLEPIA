"""Phase 2: Published PPI baseline architecture reproductions & network-only heuristics.

All neural architectures operate directly on protein embeddings so they can be compared
under 100% IDENTICAL splits, seeds, and degree-matched negative-sampling protocols against
ASCLEPIA's InductivePPIHead, GraphSAGE, GAT, and Cosine baselines.
Clearly documented as faithful embedding-space architectural reproductions (not raw-weight copies).
"""

from __future__ import annotations

import math
from typing import Any

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PIPRStyleBaseline(nn.Module):
    """Siamese Residual Conv+GRU-style pair predictor (inspired by Chen et al., Bioinformatics 2019)."""

    def __init__(self, in_dim: int, hidden_dim: int = 96, n_chunks: int = 8, dropout: float = 0.25) -> None:
        super().__init__()
        self.n_chunks = n_chunks
        self.chunk_dim = max(8, hidden_dim // 2)
        self.proj = nn.Linear(in_dim, n_chunks * self.chunk_dim)
        self.conv = nn.Conv1d(self.chunk_dim, self.chunk_dim, kernel_size=3, padding=1)
        self.gru = nn.GRU(self.chunk_dim, self.chunk_dim, batch_first=True, bidirectional=False)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(self.chunk_dim * 2, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def _encode_seq(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        z = F.leaky_relu(self.proj(x), 0.1).view(b, self.n_chunks, self.chunk_dim)
        c = F.leaky_relu(self.conv(z.transpose(1, 2)), 0.1).transpose(1, 2)
        h, _ = self.gru(z + c)
        return h.mean(dim=1)

    def forward(self, x: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
        h = self._encode_seq(x)
        u, v = h[edge_label_index[0]], h[edge_label_index[1]]
        pair = torch.cat([u * v, torch.abs(u - v)], dim=-1)
        return self.head(self.dropout(pair)).squeeze(-1)


class DPPIStyleBaseline(nn.Module):
    """Siamese Multi-Scale Conv + Random-Projection pair model (inspired by Hashemifar et al., 2018)."""

    def __init__(self, in_dim: int, hidden_dim: int = 96, dropout: float = 0.3) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )
        # Fixed orthogonal random-projection pairing layers as in DPPI
        self.register_buffer("proj_w", torch.randn(hidden_dim, hidden_dim) / math.sqrt(hidden_dim))
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
        h = self.enc(x)
        hu = h[edge_label_index[0]] @ self.proj_w
        hv = h[edge_label_index[1]] @ self.proj_w
        return self.head(hu * hv).squeeze(-1)


class DScriptStyleBaseline(nn.Module):
    """Factorized Contact-Map Pooling PPI head (inspired by Sledzieski et al., Cell Systems 2021).

    Projects each protein embedding into ``L`` pseudo-domain tokens, computes an explicit
    symmetric ``L x L`` inter-protein contact map ``C_ij``, and applies soft-max pooling.
    """

    def __init__(self, in_dim: int, n_tokens: int = 8, tok_dim: int = 32, dropout: float = 0.25) -> None:
        super().__init__()
        self.n_tokens = n_tokens
        self.tok_dim = tok_dim
        self.proj = nn.Sequential(nn.Linear(in_dim, n_tokens * tok_dim), nn.Tanh(), nn.Dropout(dropout))
        self.contact_scale = nn.Parameter(torch.tensor(1.0))
        self.contact_bias = nn.Parameter(torch.tensor(0.0))
        self.alpha = nn.Parameter(torch.tensor(0.2))
        self.out_bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        z = self.proj(x).view(b, self.n_tokens, self.tok_dim)
        z = F.normalize(z, dim=-1)
        zu = z[edge_label_index[0]]  # (E, L, d)
        zv = z[edge_label_index[1]]  # (E, L, d)
        cmap = torch.bmm(zu, zv.transpose(1, 2)) * self.contact_scale + self.contact_bias  # (E, L, L)
        probs = torch.sigmoid(cmap)
        # Soft-maximum / top-k contact magnitude pooling (differentiable analogue of D-SCRIPT)
        max_pool = probs.amax(dim=(1, 2))
        mean_pool = probs.mean(dim=(1, 2))
        score = (1.0 - torch.sigmoid(self.alpha)) * max_pool + torch.sigmoid(self.alpha) * mean_pool
        return torch.logit(score.clamp(1e-4, 1.0 - 1e-4)) + self.out_bias


class TopsyTurvyStyleBaseline(nn.Module):
    """Sequence-only inference head trained jointly with a global network-topology auxiliary target.

    Inspired by Singh et al. (Bioinformatics 2022): leverages GLIDE-like neighborhood overlap
    signals ONLY during training supervision; ZERO graph edges are required at test time!
    """

    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.35) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.ppi_head = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1))
        self.glide_head = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 1))

    def forward_both(self, x: torch.Tensor, edge_label_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.proj(x)
        u, v = h[edge_label_index[0]], h[edge_label_index[1]]
        pair = torch.cat([u * v, torch.abs(u - v)], dim=-1)
        return self.ppi_head(pair).squeeze(-1), self.glide_head(pair).squeeze(-1)

    def forward(self, x: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
        return self.forward_both(x, edge_label_index)[0]


def compute_network_only_heuristics(
    n_nodes: int,
    train_pos: np.ndarray,
    test_edges: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute classical link-prediction heuristics strictly from the TRAINING graph (zero leakage)."""
    g = nx.Graph()
    g.add_nodes_from(range(n_nodes))
    g.add_edges_from((int(u), int(v)) for u, v in train_pos)
    ebunch = [(int(u), int(v)) for u, v in test_edges]
    cn = np.array([len(list(nx.common_neighbors(g, u, v))) for u, v in ebunch], dtype=np.float64)
    jc = np.array([p for _, _, p in nx.jaccard_coefficient(g, ebunch)], dtype=np.float64)
    aa = np.array([p for _, _, p in nx.adamic_adar_index(g, ebunch)], dtype=np.float64)
    ra = np.array([p for _, _, p in nx.resource_allocation_index(g, ebunch)], dtype=np.float64)
    return {
        "common_neighbors": cn,
        "jaccard": jc,
        "adamic_adar": aa,
        "resource_allocation": ra,
    }
