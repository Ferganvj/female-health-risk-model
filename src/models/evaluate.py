"""Model evaluation: metrics, threshold selection, and plots."""

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)

_DPI = 150
_COLORS = ["#4C72B0", "#DD8452", "#55A868"]


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
) -> dict:
    """Compute a comprehensive set of binary classification metrics."""
    tn = ((y_true == 0) & (y_pred == 0)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    fn = ((y_true == 1) & (y_pred == 0)).sum()
    tp = ((y_true == 1) & (y_pred == 1)).sum()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    ppv = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan

    return {
        "model": model_name,
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
        "brier_score": brier_score_loss(y_true, y_prob),
        "n_test": len(y_true),
        "n_positive": int(y_true.sum()),
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    strategy: str = "youden",
) -> float:
    """
    Find the optimal classification threshold.

    strategy='youden': maximise sensitivity + specificity - 1 (Youden's J)
    strategy='f1':     maximise F1 score
    """
    if strategy == "youden":
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        j = tpr - fpr
        return float(thresholds[np.argmax(j)])
    elif strategy == "f1":
        precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
        f1 = np.where(
            precision + recall > 0,
            2 * precision * recall / (precision + recall),
            0,
        )
        return float(thresholds[np.argmax(f1[:-1])])
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def _save(fig: plt.Figure, path: Path, name: str) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    fig.savefig(path / name, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved: %s/%s", path, name)


def plot_roc_curves(
    results: dict[str, dict],
    y_true: np.ndarray,
    probs: dict[str, np.ndarray],
    target_name: str,
    save_path: Path,
) -> None:
    """Overlay ROC curves for all models on a single plot."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random (AUC=0.50)")
    for color, (model_name, res) in zip(_COLORS, results.items()):
        fpr, tpr, _ = roc_curve(y_true, probs[model_name])
        ax.plot(fpr, tpr, color=color, linewidth=1.8,
                label=f"{model_name} (AUC={res['roc_auc']:.3f})")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves — {target_name.replace('_', ' ').title()}")
    ax.legend(fontsize=8)
    _save(fig, save_path, f"{target_name}_roc_curves.png")


def plot_pr_curves(
    results: dict[str, dict],
    y_true: np.ndarray,
    probs: dict[str, np.ndarray],
    target_name: str,
    save_path: Path,
) -> None:
    """Overlay Precision-Recall curves for all models."""
    fig, ax = plt.subplots(figsize=(6, 5))
    baseline = y_true.mean()
    ax.axhline(baseline, color="k", linestyle="--", linewidth=0.8,
               label=f"Baseline (AP={baseline:.2f})")
    for color, (model_name, res) in zip(_COLORS, results.items()):
        precision, recall, _ = precision_recall_curve(y_true, probs[model_name])
        ax.plot(recall, precision, color=color, linewidth=1.8,
                label=f"{model_name} (AP={res['pr_auc']:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curves — {target_name.replace('_', ' ').title()}")
    ax.legend(fontsize=8)
    _save(fig, save_path, f"{target_name}_pr_curves.png")


def plot_calibration_curves(
    y_true: np.ndarray,
    probs: dict[str, np.ndarray],
    target_name: str,
    save_path: Path,
    n_bins: int = 10,
) -> None:
    """Calibration curves: fraction positives vs mean predicted probability."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Perfect calibration")
    for color, (model_name, y_prob) in zip(_COLORS, probs.items()):
        frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)
        ax.plot(mean_pred, frac_pos, marker="o", markersize=4, color=color,
                linewidth=1.5, label=model_name)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title(f"Calibration Curves — {target_name.replace('_', ' ').title()}")
    ax.legend(fontsize=8)
    _save(fig, save_path, f"{target_name}_calibration.png")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    target_name: str,
    save_path: Path,
) -> None:
    """Normalized confusion matrix."""
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        normalize="true",
        ax=ax,
        colorbar=False,
        cmap="Blues",
    )
    ax.set_title(f"{model_name} — {target_name.replace('_', ' ').title()}")
    _save(fig, save_path, f"{target_name}_cm_{model_name}.png")


def evaluate_all_models(
    models: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    target_name: str,
    save_dir: Path,
    threshold_strategy: str = "youden",
) -> pd.DataFrame:
    """
    Run full evaluation for all models on the held-out test set.

    Generates and saves all plots.
    Returns a DataFrame comparing metrics across models.
    """
    save_dir = Path(save_dir)
    y_true = y_test.values.astype(int)
    results: dict[str, dict] = {}
    probs: dict[str, np.ndarray] = {}

    for model_name, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        threshold = find_optimal_threshold(y_true, y_prob, strategy=threshold_strategy)
        y_pred = (y_prob >= threshold).astype(int)

        metrics = compute_metrics(y_true, y_prob, y_pred, model_name)
        metrics["threshold"] = threshold
        results[model_name] = metrics
        probs[model_name] = y_prob

        plot_confusion_matrix(y_true, y_pred, model_name, target_name, save_dir)

    plot_roc_curves(results, y_true, probs, target_name, save_dir)
    plot_pr_curves(results, y_true, probs, target_name, save_dir)
    plot_calibration_curves(y_true, probs, target_name, save_dir)

    metrics_df = pd.DataFrame(results).T
    out_path = save_dir / f"{target_name}_metrics.csv"
    metrics_df.to_csv(out_path)
    logger.info("Saved metrics: %s", out_path)

    return metrics_df
