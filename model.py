"""Two-layer GCN model for node classification."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from gcn_layer import GraphConvolution


class GCN(nn.Module):
    """A compact two-layer GCN for teaching node classification."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        self.gcn1 = GraphConvolution(input_dim, hidden_dim)
        self.gcn2 = GraphConvolution(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        hidden = self.gcn1(features, adjacency)
        hidden = F.relu(hidden)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        logits = self.gcn2(hidden, adjacency)
        return logits
