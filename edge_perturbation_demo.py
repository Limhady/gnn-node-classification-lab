"""Compare node classification performance under simple graph edge perturbations."""

from __future__ import annotations

import copy
import random
from pathlib import Path

import networkx as nx

from config import EDGE_DROP_RATIO, NOISE_EDGE_RATIO, RANDOM_SEED
from graph_data import create_synthetic_community_graph, dataset_from_graph
from train import train_one_dataset


def drop_random_edges(graph: nx.Graph, drop_ratio: float, seed: int = RANDOM_SEED) -> nx.Graph:
    """Randomly remove a ratio of edges from the graph."""
    random.seed(seed)
    perturbed = copy.deepcopy(graph)
    edges = list(perturbed.edges())
    random.shuffle(edges)

    drop_count = int(len(edges) * drop_ratio)
    perturbed.remove_edges_from(edges[:drop_count])

    return perturbed


def add_noise_edges(graph: nx.Graph, noise_ratio: float, seed: int = RANDOM_SEED) -> nx.Graph:
    """Randomly add new edges that did not exist in the graph."""
    random.seed(seed)
    perturbed = copy.deepcopy(graph)

    nodes = list(perturbed.nodes())
    add_count = int(perturbed.number_of_edges() * noise_ratio)
    added = 0

    while added < add_count:
        u, v = random.sample(nodes, 2)
        if not perturbed.has_edge(u, v):
            perturbed.add_edge(u, v)
            added += 1

    return perturbed


def run_case(case_name: str, graph: nx.Graph, base_dataset) -> dict[str, float]:
    """Train and evaluate a perturbed graph case."""
    dataset = dataset_from_graph(graph, base_dataset.features, base_dataset.labels)
    print(f"\n=== {case_name} ===")
    result = train_one_dataset(dataset, verbose=False)
    print(
        f"Final Test Accuracy: {result['test_acc']:.4f} | "
        f"Validation Accuracy: {result['val_acc']:.4f}"
    )
    return result


def main() -> None:
    base_dataset = create_synthetic_community_graph()

    original_graph = base_dataset.graph
    dropped_graph = drop_random_edges(original_graph, EDGE_DROP_RATIO)
    noisy_graph = add_noise_edges(original_graph, NOISE_EDGE_RATIO)

    results = {
        "original": run_case("Original Graph", original_graph, base_dataset),
        "edge_dropped": run_case("Random Edge Dropped Graph", dropped_graph, base_dataset),
        "noise_added": run_case("Random Noise Edge Added Graph", noisy_graph, base_dataset),
    }

    output_path = Path("results/edge_perturbation_results.txt")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        for case, metrics in results.items():
            file.write(f"[{case}]\n")
            for key, value in metrics.items():
                file.write(f"{key}: {value}\n")
            file.write("\n")

    print(f"\nPerturbation results saved to {output_path}")


if __name__ == "__main__":
    main()
