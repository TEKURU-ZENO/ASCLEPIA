"""PyTorch Geometric GNN architectures and baselines for PPI link prediction."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _require_pyg():
    try:
        from torch_geometric.nn import GATConv, SAGEConv
    except Exception as exc:
        raise ImportError(
            "torch_geometric is required for GraphSAGEPPI/GATPPI but could not be imported "
            f"in this environment: {type(exc).__name__}: {exc}"
        ) from exc
    return SAGEConv, GATConv


class GraphSAGEPPI(nn.Module):
    """Two-layer GraphSAGE encoder with bilinear/dot-product link prediction head."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        SAGEConv, _ = _require_pyg()
        self.conv1 = SAGEConv(in_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.dropout = dropout
        self.link_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x, edge_index)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, edge_index)
        return h

    def decode(self, z: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
        src = z[edge_label_index[0]]
        dst = z[edge_label_index[1]]
        # Symmetric interaction representation (Hadamard + absolute difference)
        feat = torch.cat([src * dst, torch.abs(src - dst)], dim=-1)
        return self.link_head(feat).squeeze(-1)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_label_index: torch.Tensor
    ) -> torch.Tensor:
        return self.decode(self.encode(x, edge_index), edge_label_index)


class GATPPI(nn.Module):
    """Two-layer Graph Attention Network encoder for PPI link prediction."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        _, GATConv = _require_pyg()
        per_head = max(hidden_dim // heads, 8)
        self.conv1 = GATConv(in_dim, per_head, heads=heads, dropout=dropout)
        self.conv2 = GATConv(per_head * heads, hidden_dim, heads=1, concat=False, dropout=dropout)
        self.dropout = dropout
        self.link_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x, edge_index)
        h = F.elu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, edge_index)

    def decode(self, z: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
        src = z[edge_label_index[0]]
        dst = z[edge_label_index[1]]
        feat = torch.cat([src * dst, torch.abs(src - dst)], dim=-1)
        return self.link_head(feat).squeeze(-1)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_label_index: torch.Tensor
    ) -> torch.Tensor:
        return self.decode(self.encode(x, edge_index), edge_label_index)


class PairwiseStabilityHead(nn.Module):
    """Small MC-dropout MLP head for protein stability delta (ddG) proxy prediction."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class InductivePPIHead(nn.Module):
    """Cold-start-safe pairwise PPI predictor for unseen node-disjoint proteins.

    Avoids zero-neighbor message-passing covariate shift by operating directly on
    LayerNorm'd pretrained protein language model embeddings with cosine skip connection.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.35) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
        )
        pair_dim = (hidden_dim // 2) * 2 + 1  # Hadamard + |diff| + raw cosine
        self.head = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
        xn = self.norm(x)
        h = self.proj(xn)
        u, v = edge_label_index[0], edge_label_index[1]
        hu, hv = h[u], h[v]
        cos = F.cosine_similarity(x[u], x[v], dim=-1, eps=1e-8).unsqueeze(-1)
        feat = torch.cat([hu * hv, torch.abs(hu - hv), cos], dim=-1)
        return self.head(feat).squeeze(-1)
