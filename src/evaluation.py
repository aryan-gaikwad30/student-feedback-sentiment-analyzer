"""Model evaluation metrics, comparison tables, and visualization generators."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.utils import REPORTS_DIR, SENTIMENT_ORDER


def compute_classification_metrics(
    y_true: pd.Series | np.ndarray | list[str],
    y_pred: pd.Series | np.ndarray | list[str],
    labels: list[str] = SENTIMENT_ORDER,
) -> dict[str, Any]:
    """Compute overall and per-class classification metrics."""
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    prec_weighted = float(
        precision_score(y_true, y_pred, average="weighted", zero_division=0)
    )
    rec_weighted = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "precision_weighted": round(prec_weighted, 4),
        "recall_weighted": round(rec_weighted, 4),
        "f1_weighted": round(f1_weighted, 4),
        "per_class": {
            lbl: {
                "precision": round(float(report_dict[lbl]["precision"]), 4),
                "recall": round(float(report_dict[lbl]["recall"]), 4),
                "f1_score": round(float(report_dict[lbl]["f1-score"]), 4),
                "support": int(report_dict[lbl]["support"]),
            }
            for lbl in labels
        },
        "confusion_matrix": cm.tolist(),
        "labels": labels,
    }


def save_classification_report_csv(
    y_true: pd.Series | np.ndarray | list[str],
    y_pred: pd.Series | np.ndarray | list[str],
    output_path: Path = REPORTS_DIR / "classification_report.csv",
    labels: list[str] = SENTIMENT_ORDER,
) -> pd.DataFrame:
    """Save detailed per-class and aggregate classification report to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_dict = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    rows: list[dict[str, Any]] = []
    for key in [*labels, "macro avg", "weighted avg"]:
        if key in report_dict and isinstance(report_dict[key], dict):
            entry = report_dict[key]
            rows.append(
                {
                    "class": key,
                    "precision": round(float(entry["precision"]), 4),
                    "recall": round(float(entry["recall"]), 4),
                    "f1_score": round(float(entry["f1-score"]), 4),
                    "support": int(entry["support"]),
                }
            )
    if "accuracy" in report_dict:
        total_support = sum(int(report_dict[lbl]["support"]) for lbl in labels)
        rows.append(
            {
                "class": "accuracy",
                "precision": round(float(report_dict["accuracy"]), 4),
                "recall": round(float(report_dict["accuracy"]), 4),
                "f1_score": round(float(report_dict["accuracy"]), 4),
                "support": total_support,
            }
        )
    df_report = pd.DataFrame(rows)
    df_report.to_csv(output_path, index=False, encoding="utf-8")
    return df_report


def save_confusion_matrix_plot(
    cm: np.ndarray | list[list[int]],
    model_name: str,
    output_path: Path = REPORTS_DIR / "confusion_matrix.png",
    labels: list[str] = SENTIMENT_ORDER,
) -> Path:
    """Generate and save a clean confusion matrix heatmap image."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm_arr = np.asarray(cm, dtype=int)

    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=160)
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Sample Count", rotation=-90, va="bottom", fontsize=10)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        title=f"Confusion Matrix — {model_name}",
        ylabel="Actual Sentiment",
        xlabel="Predicted Sentiment",
    )
    ax.title.set_fontsize(12)
    ax.title.set_fontweight("bold")

    thresh = cm_arr.max() / 2.0 if cm_arr.size else 0.0
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            count = cm_arr[i, j]
            pct = (count / row_sums[i, 0] * 100.0) if row_sums[i, 0] > 0 else 0.0
            color = "white" if count > thresh else "#1f2937"
            ax.text(
                j,
                i,
                f"{count}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=10,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_class_distribution_plot(
    class_counts: dict[str, int],
    output_path: Path = REPORTS_DIR / "class_distribution.png",
    labels: list[str] = SENTIMENT_ORDER,
) -> Path:
    """Generate and save a bar chart showing dataset class distribution."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts = [int(class_counts.get(lbl, 0)) for lbl in labels]
    total = sum(counts)
    colors = ["#16a34a", "#64748b", "#dc2626"]

    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=160)
    bars = ax.bar(labels, counts, color=colors, width=0.55, edgecolor="#1e293b", linewidth=0.6)
    ax.set_title("Cleaned Dataset Class Distribution", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Feedback Records")
    ax.set_ylim(0, max(counts) * 1.18 if counts else 10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    for bar, count in zip(bars, counts):
        pct = (count / total * 100.0) if total else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + (max(counts) * 0.025 if counts else 0.5),
            f"{count}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#1e293b",
        )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
