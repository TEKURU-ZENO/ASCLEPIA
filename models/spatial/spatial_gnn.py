"""PyTorch Geometric Spatial Domain GCN and non-spatial MLP baseline."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class SpatialDomainGCN(nn.Module):
    """Two-layer Graph Convolutional Network for spatial tissue domain classification."""

    def __init__(self, in_dim: int, hidden_dim: int, n_classes: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, n_classes)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv1(x, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, edge_index)


class NonSpatialMLP(nn.Module):
    """Expression-only baseline without spatial graph message passing."""

    def __init__(self, in_dim: int, hidden_dim: int, n_classes: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
