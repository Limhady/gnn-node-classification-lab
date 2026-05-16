"""Train a small GCN on a synthetic node classification graph."""

from __future__ import annotations

import csv
from pathlib import Path

import torch
import torch.nn.functional as F

from config import DROPOUT, EPOCHS, FEATURE_DIM, HIDDEN_DIM, LEARNING_RATE, LOG_INTERVAL, NUM_CLASSES, WEIGHT_DECAY
from graph_data import GraphDataset, create_synthetic_community_graph, set_seed
from model import GCN


def accuracy(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> float:
    """Compute classification accuracy on a selected node mask."""
    if mask.sum().item() == 0:
        return 0.0
    predictions = logits[mask].argmax(dim=1)
    correct = (predictions == labels[mask]).sum().item()
    return correct / mask.sum().item()


def train_one_dataset(dataset: GraphDataset, verbose: bool = True) -> dict[str, float]:
    """Train a two-layer GCN and return final metrics."""
    set_seed()

    model = GCN(
        input_dim=FEATURE_DIM,
        hidden_dim=HIDDEN_DIM,
        output_dim=NUM_CLASSES,
        dropout=DROPOUT,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    history: list[dict[str, float]] = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()

        logits = model(dataset.features, dataset.adjacency)
        loss = F.cross_entropy(logits[dataset.train_mask], dataset.labels[dataset.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(dataset.features, dataset.adjacency)
            train_acc = accuracy(logits, dataset.labels, dataset.train_mask)
            val_acc = accuracy(logits, dataset.labels, dataset.val_mask)
            test_acc = accuracy(logits, dataset.labels, dataset.test_mask)

        history.append(
            {
                "epoch": epoch,
                "loss": float(loss.item()),
                "train_acc": train_acc,
                "val_acc": val_acc,
                "test_acc": test_acc,
            }
        )

        if verbose and (epoch == 1 or epoch % LOG_INTERVAL == 0 or epoch == EPOCHS):
            print(
                f"Epoch {epoch:03d} | "
                f"Loss {loss.item():.4f} | "
                f"Train {train_acc:.3f} | Val {val_acc:.3f} | Test {test_acc:.3f}"
            )

    save_history(history)
    return history[-1]


def save_history(history: list[dict[str, float]], path: str = "results/training_history.csv") -> None:
    """Save training metrics as a CSV file."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["epoch", "loss", "train_acc", "val_acc", "test_acc"])
        writer.writeheader()
        writer.writerows(history)


def main() -> None:
    dataset = create_synthetic_community_graph()
    final_metrics = train_one_dataset(dataset)

    print("\nFinal metrics:")
    for key, value in final_metrics.items():
        if key == "epoch":
            print(f"{key}: {value}")
        else:
            print(f"{key}: {value:.4f}")

    print("\nTraining history saved to results/training_history.csv")


if __name__ == "__main__":
    main()
