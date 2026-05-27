"""Unit tests for src/models/evaluate.py."""

import numpy as np
import pytest

from src.models.evaluate import compute_metrics, find_optimal_threshold


@pytest.fixture()
def perfect_binary() -> tuple[np.ndarray, np.ndarray]:
    """A perfectly separable case: probs match labels exactly."""
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    return y_true, y_prob


@pytest.fixture()
def random_binary(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=200)
    y_prob = rng.uniform(0, 1, size=200)
    return y_true, y_prob


def test_compute_metrics_perfect_auc(perfect_binary: tuple) -> None:
    y_true, y_prob = perfect_binary
    y_pred = (y_prob >= 0.5).astype(int)
    metrics = compute_metrics(y_true, y_prob, y_pred, "test_model")
    assert pytest.approx(metrics["roc_auc"], abs=1e-6) == 1.0


def test_compute_metrics_returns_all_keys(perfect_binary: tuple) -> None:
    y_true, y_prob = perfect_binary
    y_pred = (y_prob >= 0.5).astype(int)
    metrics = compute_metrics(y_true, y_prob, y_pred, "test_model")
    expected_keys = {
        "model", "roc_auc", "pr_auc", "f1_weighted", "f1_macro",
        "precision", "recall", "specificity", "ppv", "npv",
        "brier_score", "n_test", "n_positive",
    }
    assert expected_keys.issubset(set(metrics.keys()))


def test_compute_metrics_brier_score_perfect(perfect_binary: tuple) -> None:
    y_true, y_prob = perfect_binary
    y_pred = (y_prob >= 0.5).astype(int)
    metrics = compute_metrics(y_true, y_prob, y_pred, "test")
    # Near-perfect probabilities → low Brier score
    assert metrics["brier_score"] < 0.1


def test_compute_metrics_n_positive(perfect_binary: tuple) -> None:
    y_true, y_prob = perfect_binary
    y_pred = (y_prob >= 0.5).astype(int)
    metrics = compute_metrics(y_true, y_prob, y_pred, "test")
    assert metrics["n_positive"] == int(y_true.sum())
    assert metrics["n_test"] == len(y_true)


def test_find_optimal_threshold_youden(perfect_binary: tuple) -> None:
    y_true, y_prob = perfect_binary
    threshold = find_optimal_threshold(y_true, y_prob, strategy="youden")
    # For perfectly separable data the threshold should be between 0.3 and 0.7
    assert 0.3 <= threshold <= 0.7


def test_find_optimal_threshold_f1(perfect_binary: tuple) -> None:
    y_true, y_prob = perfect_binary
    threshold = find_optimal_threshold(y_true, y_prob, strategy="f1")
    assert 0.0 < threshold < 1.0


def test_find_optimal_threshold_invalid_strategy(perfect_binary: tuple) -> None:
    y_true, y_prob = perfect_binary
    with pytest.raises(ValueError, match="Unknown strategy"):
        find_optimal_threshold(y_true, y_prob, strategy="invalid")


def test_specificity_correct() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.4, 0.6, 0.9])
    y_pred = np.array([0, 0, 1, 1])
    metrics = compute_metrics(y_true, y_prob, y_pred, "test")
    assert pytest.approx(metrics["specificity"]) == 1.0
    assert pytest.approx(metrics["recall"]) == 1.0
