"""Visualize the synthetic graph used by the GCN demo."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

from graph_data import create_synthetic_community_graph


def visualize_graph(output_path: str = "figures/synthetic_graph.png") -> None:
    """Draw the synthetic graph with node colors corresponding to labels."""
    dataset = create_synthetic_community_graph()
    graph = dataset.graph
    labels = dataset.labels.numpy()

    position = nx.spring_layout(graph, seed=42)

    plt.figure(figsize=(8, 6))
    nx.draw_networkx_edges(graph, position, alpha=0.25, width=0.8)
    nx.draw_networkx_nodes(
        graph,
        position,
        node_size=90,
        node_color=labels,
        cmap=plt.cm.Set2,
        edgecolors="black",
        linewidths=0.3,
    )
    plt.title("Synthetic Graph for Node Classification")
    plt.axis("off")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()

    print(f"Graph visualization saved to {output_path}")


if __name__ == "__main__":
    visualize_graph()
