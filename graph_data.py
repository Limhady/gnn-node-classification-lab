"""Utilities for creating synthetic graph data for node classification."""

from __future__ import annotations

import random
from dataclasses import dataclass

import networkx as nx
import numpy as np
import torch

from config import (
    FEATURE_DIM,
    INTER_CLASS_EDGE_PROB,
    INTRA_CLASS_EDGE_PROB,
    NUM_CLASSES,
    NUM_NODES,
    RANDOM_SEED,
    TRAIN_RATIO,
    VAL_RATIO,
)


@dataclass
class GraphDataset:
    """Container for a small graph node classification dataset."""

    graph: nx.Graph
    features: torch.Tensor
    labels: torch.Tensor
    adjacency: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set random seeds for reproducible teaching experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def create_synthetic_community_graph(
    num_nodes: int = NUM_NODES,
    num_classes: int = NUM_CLASSES,
    feature_dim: int = FEATURE_DIM,
    intra_prob: float = INTRA_CLASS_EDGE_PROB,
    inter_prob: float = INTER_CLASS_EDGE_PROB,
    seed: int = RANDOM_SEED,
) -> GraphDataset:
    """Create a simple graph where nodes in the same class are more connected."""
    set_seed(seed)

    labels_np = np.arange(num_nodes) % num_classes
    np.random.shuffle(labels_np)

    graph = nx.Graph()
    graph.add_nodes_from(range(num_nodes))

    for i in range(num_nodes):
        graph.nodes[i]["label"] = int(labels_np[i])

    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            same_class = labels_np[i] == labels_np[j]
            prob = intra_prob if same_class else inter_prob
            if np.random.rand() < prob:
                graph.add_edge(i, j)

    # Avoid isolated nodes, because they are not useful for demonstrating aggregation.
    for node in range(num_nodes):
        if graph.degree[node] == 0:
            same_label_nodes = np.where(labels_np == labels_np[node])[0]
            candidate = int(np.random.choice(same_label_nodes[same_label_nodes != node]))
            graph.add_edge(node, candidate)

    class_centers = np.random.normal(0, 1.5, size=(num_classes, feature_dim))
    features_np = class_centers[labels_np] + np.random.normal(0, 0.6, size=(num_nodes, feature_dim))

    features = torch.tensor(features_np, dtype=torch.float32)
    labels = torch.tensor(labels_np, dtype=torch.long)
    adjacency = normalize_adjacency(nx.to_numpy_array(graph, dtype=np.float32))

    train_mask, val_mask, test_mask = create_split_masks(labels_np, num_classes)

    return GraphDataset(
        graph=graph,
        features=features,
        labels=labels,
        adjacency=adjacency,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )


def normalize_adjacency(adjacency_np: np.ndarray) -> torch.Tensor:
    """Apply the common GCN normalization: D^(-1/2) (A + I) D^(-1/2)."""
    adjacency_np = adjacency_np.copy()
    adjacency_np += np.eye(adjacency_np.shape[0], dtype=np.float32)

    degree = adjacency_np.sum(axis=1)
    degree_inv_sqrt = np.power(degree, -0.5)
    degree_inv_sqrt[np.isinf(degree_inv_sqrt)] = 0.0

    degree_matrix = np.diag(degree_inv_sqrt)
    normalized = degree_matrix @ adjacency_np @ degree_matrix

    return torch.tensor(normalized, dtype=torch.float32)


def create_split_masks(labels_np: np.ndarray, num_classes: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create class-balanced train, validation, and test masks."""
    num_nodes = len(labels_np)
    train_mask = np.zeros(num_nodes, dtype=bool)
    val_mask = np.zeros(num_nodes, dtype=bool)
    test_mask = np.zeros(num_nodes, dtype=bool)

    for cls in range(num_classes):
        cls_indices = np.where(labels_np == cls)[0]
        np.random.shuffle(cls_indices)

        train_count = max(1, int(len(cls_indices) * TRAIN_RATIO))
        val_count = max(1, int(len(cls_indices) * VAL_RATIO))

        train_indices = cls_indices[:train_count]
        val_indices = cls_indices[train_count : train_count + val_count]
        test_indices = cls_indices[train_count + val_count :]

        train_mask[train_indices] = True
        val_mask[val_indices] = True
        test_mask[test_indices] = True

    return (
        torch.tensor(train_mask),
        torch.tensor(val_mask),
        torch.tensor(test_mask),
    )


def dataset_from_graph(graph: nx.Graph, features: torch.Tensor, labels: torch.Tensor) -> GraphDataset:
    """Build a dataset object from an existing graph while keeping features and labels."""
    adjacency = normalize_adjacency(nx.to_numpy_array(graph, dtype=np.float32))
    train_mask, val_mask, test_mask = create_split_masks(labels.numpy(), int(labels.max().item()) + 1)
    return GraphDataset(graph, features, labels, adjacency, train_mask, val_mask, test_mask)
