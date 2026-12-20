"""Small helpers: seeding, device selection, JSON I/O and plotting."""

import json
import os
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_training_curves(runs: list, path: str) -> None:
    """Loss (top row) and accuracy (bottom row) curves, one column per run."""
    n = len(runs)
    fig, axes = plt.subplots(2, n, figsize=(4.2 * n, 7), squeeze=False)
    for col, run in enumerate(runs):
        hist = run["history"]
        epochs = range(1, len(hist["train_loss"]) + 1)
        ax = axes[0][col]
        ax.plot(epochs, hist["train_loss"], label="train")
        ax.plot(epochs, hist["val_loss"], label="validation")
        ax.set_title(run["label"], fontsize=9)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.grid(alpha=0.3)
        ax.legend()
        ax = axes[1][col]
        ax.plot(epochs, [a * 100 for a in hist["train_acc"]], label="train")
        ax.plot(epochs, [a * 100 for a in hist["val_acc"]], label="validation")
        ax.set_xlabel("epoch")
        ax.set_ylabel("accuracy (%)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Training and validation curves", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_accuracy_comparison(runs: list, path: str) -> None:
    labels = [r["label"].replace(" + ", "\n+ ").replace(" (", "\n(") for r in runs]
    accs = [r["test_accuracy"] * 100 for r in runs]
    fig, ax = plt.subplots(figsize=(1.9 * len(runs) + 3, 5))
    bars = ax.bar(range(len(runs)), accs, color="#4C78A8")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, acc + 0.4, f"{acc:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("test accuracy (%)")
    ax.set_ylim(max(0, min(accs) - 10), min(100, max(accs) + 5))
    ax.set_title("CIFAR-10 test accuracy by model")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(matrix, class_names, title: str, path: str) -> None:
    matrix = np.array(matrix)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.set_title(title)
    threshold = matrix.max() / 2.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=7,
                    color="white" if matrix[i, j] > threshold else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
