"""Build plots, summary metrics and the README results section from saved runs."""

import os
import re

from .config import EXPERIMENTS
from .data import CLASSES
from .utils import (load_json, plot_accuracy_comparison, plot_confusion_matrix,
                    plot_training_curves, save_json)

START, END = "<!-- RESULTS_START -->", "<!-- RESULTS_END -->"


def _load_runs(results_dir: str) -> list:
    runs = []
    for exp in EXPERIMENTS:
        path = os.path.join(results_dir, "runs", f"{exp['name']}.json")
        if os.path.exists(path):
            runs.append(load_json(path))
    return runs


def _build_markdown(runs: list, best: dict) -> str:
    lines = ["| Model | Parameters | Epochs | Best val. acc. | Test acc. | Train time (s) |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in runs:
        lines.append(f"| {r['label']} | {r['parameters']:,} | {r['config']['epochs']} | "
                     f"{r['best_val_accuracy'] * 100:.2f}% | {r['test_accuracy'] * 100:.2f}% | "
                     f"{r['train_time_sec']:.0f} |")
    lines.append("")

    lines.append("**Step-by-step change in test accuracy**")
    lines.append("")
    for prev, cur in zip(runs, runs[1:]):
        delta = (cur["test_accuracy"] - prev["test_accuracy"]) * 100
        lines.append(f"- {prev['label']} -> {cur['label']}: "
                     f"{prev['test_accuracy'] * 100:.2f}% -> {cur['test_accuracy'] * 100:.2f}% "
                     f"({delta:+.2f} points)")
    lines.append("")

    ranked = sorted(best["per_class_accuracy"].items(), key=lambda kv: kv[1])
    weakest, strongest = ranked[:2], ranked[-2:]
    lines.append(f"**Per-class view of the best model ({best['label']})**")
    lines.append("")
    lines.append("- Strongest classes: " + ", ".join(f"{k} ({v * 100:.1f}%)" for k, v in reversed(strongest)))
    lines.append("- Weakest classes: " + ", ".join(f"{k} ({v * 100:.1f}%)" for k, v in weakest))
    lines.append("")
    lines.append("![Accuracy comparison](results/accuracy_comparison.png)")
    lines.append("")
    lines.append("![Training curves](results/training_curves.png)")
    lines.append("")
    lines.append("![Confusion matrix](results/confusion_matrix.png)")
    return "\n".join(lines)


def _update_readme(readme_path: str, block: str) -> None:
    if not os.path.exists(readme_path):
        return
    with open(readme_path, "r", encoding="utf-8") as f:
        text = f.read()
    pattern = re.compile(re.escape(START) + r".*?" + re.escape(END), re.DOTALL)
    replacement = f"{START}\n{block}\n{END}"
    if pattern.search(text):
        text = pattern.sub(lambda _: replacement, text)
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(text)


def build_report(results_dir: str = "results", readme_path: str = "README.md") -> dict:
    runs = _load_runs(results_dir)
    if not runs:
        raise SystemExit("No experiment results found. Run `python run_all.py` first.")

    best = max(runs, key=lambda r: r["test_accuracy"])
    plot_training_curves(runs, os.path.join(results_dir, "training_curves.png"))
    plot_accuracy_comparison(runs, os.path.join(results_dir, "accuracy_comparison.png"))
    plot_confusion_matrix(best["confusion_matrix"], CLASSES,
                          f"Confusion matrix - {best['label']}",
                          os.path.join(results_dir, "confusion_matrix.png"))

    summary = {
        "best_model": best["name"],
        "runs": {r["name"]: {
            "label": r["label"],
            "parameters": r["parameters"],
            "epochs": r["config"]["epochs"],
            "best_val_accuracy": round(r["best_val_accuracy"], 4),
            "test_accuracy": round(r["test_accuracy"], 4),
            "test_loss": round(r["test_loss"], 4),
            "train_time_sec": r["train_time_sec"],
        } for r in runs},
        "per_class_accuracy_best_model": {k: round(v, 4) for k, v in best["per_class_accuracy"].items()},
    }
    save_json(summary, os.path.join(results_dir, "metrics.json"))

    block = _build_markdown(runs, best)
    with open(os.path.join(results_dir, "results_table.md"), "w", encoding="utf-8") as f:
        f.write(block + "\n")
    _update_readme(readme_path, block)
    print(f"Report written to {results_dir}/ and {readme_path}")
    return summary


if __name__ == "__main__":
    build_report()
