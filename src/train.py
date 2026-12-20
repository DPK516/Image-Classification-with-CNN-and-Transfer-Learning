"""Training loop and single-experiment runner.

Run one experiment from the command line, e.g.:

    python -m src.train --name cnn_augmented

or run every configured experiment with ``python run_all.py``.
"""

import argparse
import copy
import os
import time

import torch
import torch.nn as nn

from .config import EXPERIMENTS
from .data import get_loaders
from .evaluate import evaluate_model, predict
from .models import build_model
from .utils import count_parameters, get_device, save_json, set_seed


def train_one_epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    use_amp = scaler is not None
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        running_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total


def run_experiment(cfg: dict, data_dir: str = "data", results_dir: str = "results",
                   models_dir: str = "saved_models") -> dict:
    """Train a model, keep the best epoch by validation accuracy, score it on the test set."""
    set_seed(cfg["seed"])
    device = get_device()
    print(f"\n=== {cfg['label']} ({cfg['name']}) on {device} ===")

    loaders = get_loaders(data_dir=data_dir, batch_size=cfg["batch_size"],
                          image_size=cfg["image_size"], augment=cfg["augment"],
                          seed=cfg["seed"], num_workers=cfg["num_workers"],
                          subset=cfg["subset"])
    model = build_model(cfg).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val, best_state = -1.0, None
    start = time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        train_loss, train_acc = train_one_epoch(model, loaders["train"], criterion,
                                                optimizer, device, scaler)
        y_true, y_pred, val_loss = predict(model, loaders["val"], device)
        val_acc = sum(int(t == p) for t, p in zip(y_true, y_pred)) / len(y_true)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        if val_acc > best_val:
            best_val, best_state = val_acc, copy.deepcopy(model.state_dict())
        print(f"epoch {epoch:02d}/{cfg['epochs']} | train loss {train_loss:.4f} acc {train_acc:.4f} "
              f"| val loss {val_loss:.4f} acc {val_acc:.4f}")

    train_time = time.time() - start
    model.load_state_dict(best_state)
    test = evaluate_model(model, loaders["test"], device)
    print(f"test accuracy: {test['accuracy']:.4f}")

    os.makedirs(models_dir, exist_ok=True)
    torch.save(best_state, os.path.join(models_dir, f"{cfg['name']}.pth"))

    result = {
        "name": cfg["name"],
        "label": cfg["label"],
        "config": {k: v for k, v in cfg.items() if k not in ("name", "label")},
        "parameters": count_parameters(model),
        "train_time_sec": round(train_time, 1),
        "best_val_accuracy": best_val,
        "test_accuracy": test["accuracy"],
        "test_loss": test["loss"],
        "per_class_accuracy": test["per_class_accuracy"],
        "confusion_matrix": test["confusion_matrix"],
        "history": history,
    }
    save_json(result, os.path.join(results_dir, "runs", f"{cfg['name']}.json"))
    return result


def main():
    parser = argparse.ArgumentParser(description="Train a single configured experiment.")
    parser.add_argument("--name", required=True, choices=[e["name"] for e in EXPERIMENTS])
    parser.add_argument("--epochs", type=int, default=None, help="override the configured epoch count")
    parser.add_argument("--subset", type=int, default=None, help="use only N training images")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--models-dir", default="saved_models")
    args = parser.parse_args()

    cfg = dict(next(e for e in EXPERIMENTS if e["name"] == args.name))
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.subset:
        cfg["subset"] = args.subset
    run_experiment(cfg, args.data_dir, args.results_dir, args.models_dir)


if __name__ == "__main__":
    main()
