"""A minimal Graph Convolution layer implemented with PyTorch matrix operations."""

from __future__ import annotations

import torch
from torch import nn


class GraphConvolution(nn.Module):
    """Graph convolution layer: A_norm X W."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim, bias=False)

    def forward(self, features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        support = self.linear(features)
        return adjacency @ support
