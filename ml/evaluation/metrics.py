"""
ml/evaluation/metrics.py
=========================
Shared evaluation utilities used by all training scripts.
"""

import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_metrics(
    y_true: List[int],
    y_pred: List[int],
    label_names: Optional[List[str]] = None,
    split: str = "test"
) -> Dict:
    """
    Compute full set of classification metrics.
    Returns a dict suitable for JSON serialization.
    """
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    macro_p = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_r = recall_score(y_true, y_pred, average="macro", zero_division=0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = classification_report(
            y_true, y_pred,
            target_names=label_names,
            output_dict=True,
            zero_division=0
        )

    cm = confusion_matrix(y_true, y_pred).tolist()

    return {
        "split": split,
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "macro_precision": round(macro_p, 6),
        "macro_recall": round(macro_r, 6),
        "per_class_report": report,
        "confusion_matrix": cm,
        "label_names": label_names or list(range(len(cm))),
        "n_samples": len(y_true)
    }


def save_metrics(metrics: Dict, out_path: Path, prefix: str = ""):
    """Save metrics JSON and print a summary."""
    out_path = Path(out_path)
    out_path.mkdir(parents=True, exist_ok=True)
    fname = f"{prefix}_metrics.json" if prefix else "metrics.json"
    fpath = out_path / fname
    with open(fpath, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[METRICS] {prefix or 'Results'} -> {fpath}")
    print(f"  Accuracy    : {metrics['accuracy']:.4f}")
    print(f"  Macro-F1    : {metrics['macro_f1']:.4f}")
    print(f"  Macro-Prec  : {metrics['macro_precision']:.4f}")
    print(f"  Macro-Recall: {metrics['macro_recall']:.4f}")
    return fpath


def plot_confusion_matrix(
    cm: List[List[int]],
    label_names: List[str],
    out_path: Path,
    title: str = "Confusion Matrix"
):
    """Save confusion matrix heatmap as PNG."""
    out_path = Path(out_path)
    out_path.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(8, len(label_names)), max(6, len(label_names))))
    cm_arr = np.array(cm)
    sns.heatmap(
        cm_arr, annot=True, fmt="d", cmap="Blues",
        xticklabels=label_names, yticklabels=label_names, ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig_path = out_path / f"{title.replace(' ', '_').lower()}.png"
    plt.savefig(fig_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrix saved -> {fig_path}")
    return fig_path

