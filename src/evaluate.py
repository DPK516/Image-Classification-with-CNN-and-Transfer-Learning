"""Evaluation helpers: loss/accuracy, per-class accuracy and confusion matrix."""

import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix

from .data import CLASSES


@torch.no_grad()
def predict(model: nn.Module, loader, device: torch.device):
    """Return (true labels, predicted labels, mean cross-entropy loss)."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    y_true, y_pred, total_loss, count = [], [], 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += criterion(logits, labels).item()
        count += labels.size(0)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
    return y_true, y_pred, total_loss / max(count, 1)


def evaluate_model(model: nn.Module, loader, device: torch.device) -> dict:
    y_true, y_pred, loss = predict(model, loader, device)
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    correct = int(matrix.trace())
    per_class = {}
    for i, name in enumerate(CLASSES):
        total = int(matrix[i].sum())
        per_class[name] = float(matrix[i, i] / total) if total else 0.0
    return {
        "loss": loss,
        "accuracy": correct / max(len(y_true), 1),
        "per_class_accuracy": per_class,
        "confusion_matrix": matrix.tolist(),
    }
