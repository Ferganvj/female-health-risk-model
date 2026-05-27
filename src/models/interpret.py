"""SHAP-based model interpretation and biomarker ranking."""

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

logger = logging.getLogger(__name__)

_DPI = 150


def _save(fig: plt.Figure, path: Path, name: str) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    fig.savefig(path / name, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved: %s/%s", path, name)


def get_shap_explainer(
    model: Any,
    X_background: pd.DataFrame,
    model_type: str,
) -> Any:
    """
    Create an appropriate SHAP explainer.

    model_type='tree':   TreeExplainer — exact, fast for RF and XGBoost
    model_type='linear': LinearExplainer — for Logistic Regression
    """
    if model_type == "tree":
        return shap.TreeExplainer(model)
    elif model_type == "linear":
        background = shap.sample(X_background, min(100, len(X_background)))
        return shap.LinearExplainer(model, background)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def _get_model_type(model_name: str) -> str:
    if model_name in ("random_forest", "xgboost"):
        return "tree"
    return "linear"


def compute_shap_values(
    explainer: Any,
    X: pd.DataFrame,
) -> shap.Explanation:
    """
    Compute SHAP values and normalise to a 2-D (n_samples × n_features) array.

    RF TreeExplainer returns shape (n_samples, n_features, 2) for binary
    classification; we extract the positive-class slice (:, :, 1).
    """
    try:
        shap_exp = explainer(X)
    except Exception:  # noqa: BLE001
        vals = explainer.shap_values(X)
        if isinstance(vals, list):
            vals = vals[1]
        return shap.Explanation(values=vals, data=X.values, feature_names=list(X.columns))

    vals = shap_exp.values
    # 3-D array → take positive-class slice
    if vals.ndim == 3:
        vals = vals[:, :, 1]
    base = shap_exp.base_values
    if hasattr(base, "__len__") and np.asarray(base).ndim == 2:
        base = np.asarray(base)[:, 1]
    return shap.Explanation(values=vals, base_values=base, data=X.values, feature_names=list(X.columns))


def plot_shap_summary(
    shap_values: shap.Explanation,
    X: pd.DataFrame,
    target_name: str,
    model_name: str,
    save_path: Path,
) -> None:
    """Beeswarm summary plot — shows feature importance with directionality."""
    plt.figure(figsize=(9, 6))
    shap.summary_plot(
        shap_values.values if hasattr(shap_values, "values") else shap_values,
        X,
        plot_type="dot",
        show=False,
        max_display=15,
    )
    plt.title(f"SHAP Summary — {model_name} / {target_name.replace('_', ' ').title()}")
    fig = plt.gcf()
    _save(fig, save_path, f"{target_name}_{model_name}_shap_beeswarm.png")


def plot_shap_bar(
    shap_values: shap.Explanation,
    X: pd.DataFrame,
    target_name: str,
    model_name: str,
    save_path: Path,
) -> None:
    """Bar chart of mean |SHAP| values — top 15 features."""
    plt.figure(figsize=(8, 5))
    shap.summary_plot(
        shap_values.values if hasattr(shap_values, "values") else shap_values,
        X,
        plot_type="bar",
        show=False,
        max_display=15,
    )
    plt.title(f"SHAP Feature Importance — {model_name} / {target_name.replace('_', ' ').title()}")
    fig = plt.gcf()
    _save(fig, save_path, f"{target_name}_{model_name}_shap_bar.png")


def plot_shap_waterfall(
    shap_values: shap.Explanation,
    sample_idx: int,
    target_name: str,
    model_name: str,
    save_path: Path,
) -> None:
    """Waterfall plot for individual prediction decomposition."""
    plt.figure(figsize=(9, 5))
    try:
        shap.plots.waterfall(shap_values[sample_idx], show=False, max_display=12)
    except Exception:  # noqa: BLE001
        logger.warning("Waterfall plot failed for sample %d", sample_idx)
        plt.close()
        return
    fig = plt.gcf()
    fig.suptitle(
        f"SHAP Waterfall — {model_name} / {target_name} / sample {sample_idx}",
        y=1.01,
    )
    _save(fig, save_path, f"{target_name}_{model_name}_shap_waterfall_{sample_idx}.png")


def plot_shap_dependence(
    shap_values: np.ndarray,
    feature_name: str,
    X: pd.DataFrame,
    interaction_feature: str,
    target_name: str,
    model_name: str,
    save_path: Path,
) -> None:
    """Dependence plot showing how one feature's SHAP value varies with another."""
    fig, ax = plt.subplots(figsize=(7, 5))
    try:
        shap.dependence_plot(
            feature_name,
            shap_values,
            X,
            interaction_index=interaction_feature,
            ax=ax,
            show=False,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Dependence plot failed (%s vs %s): %s", feature_name, interaction_feature, exc)
        plt.close(fig)
        return
    ax.set_title(
        f"SHAP Dependence: {feature_name} vs {interaction_feature}\n"
        f"{model_name} / {target_name.replace('_', ' ').title()}"
    )
    safe_name = f"{feature_name}_vs_{interaction_feature}".replace("/", "_per_")
    _save(fig, save_path, f"{target_name}_{model_name}_shap_dep_{safe_name}.png")


def rank_biomarkers(
    shap_values_dict: dict[str, shap.Explanation],
    feature_names: list[str],
    target_name: str,
    save_path: Path,
) -> pd.DataFrame:
    """
    Aggregate mean |SHAP| across tree models (RF + XGBoost).

    Returns a DataFrame sorted by ensemble mean importance.
    Saves as biomarker_ranking_{target_name}.csv.
    """
    importance: dict[str, pd.Series] = {}
    for model_name, shap_exp in shap_values_dict.items():
        vals = shap_exp.values if hasattr(shap_exp, "values") else shap_exp
        if vals.ndim == 3:
            vals = vals[:, :, 1]  # binary: positive class
        mean_abs = np.abs(vals).mean(axis=0)
        importance[model_name] = pd.Series(mean_abs, index=feature_names)

    result = pd.DataFrame(importance)
    result["ensemble_mean"] = result.mean(axis=1)
    result = result.sort_values("ensemble_mean", ascending=False).reset_index()
    result = result.rename(columns={"index": "feature"})

    out_path = Path(save_path) / f"biomarker_ranking_{target_name}.csv"
    result.to_csv(out_path, index=False)
    logger.info("Saved biomarker ranking: %s", out_path)
    return result


def run_full_interpretation(
    models: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    target_name: str,
    save_path: Path,
    dependence_pairs: list[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """
    End-to-end SHAP interpretation for all models on one target.

    Generates beeswarm, bar, waterfall (3 samples), and dependence plots.
    Returns biomarker ranking DataFrame.
    """
    save_path = Path(save_path)
    y_true = y_test.values

    if dependence_pairs is None:
        dependence_pairs = [
            ("free_androgen_index", "LBXSHBG"),
            ("fsh_lh_ratio", "bmi_category"),
            ("homa_ir", "metabolic_risk_score"),
        ]

    shap_values_dict: dict[str, shap.Explanation] = {}
    feature_names = list(X_test.columns)

    for model_name, model in models.items():
        model_type = _get_model_type(model_name)
        logger.info("Computing SHAP for %s / %s ...", model_name, target_name)

        # Get the classifier step from the pipeline for tree models
        if hasattr(model, "named_steps"):
            clf = model.named_steps.get("classifier", model)
            # Use transformed X for SHAP
            try:
                X_transformed = model.named_steps["preprocessor"].transform(X_test)
                transformed_feature_names = list(
                    model.named_steps["preprocessor"].get_feature_names_out()
                )
            except Exception:  # noqa: BLE001
                X_transformed = X_test
                transformed_feature_names = feature_names
        else:
            clf = model
            X_transformed = X_test
            transformed_feature_names = feature_names

        X_transformed_df = pd.DataFrame(X_transformed, columns=transformed_feature_names)

        explainer = get_shap_explainer(clf, X_transformed_df, model_type)
        shap_exp = compute_shap_values(explainer, X_transformed_df)
        shap_values_dict[model_name] = shap_exp

        plot_shap_summary(shap_exp, X_transformed_df, target_name, model_name, save_path)
        plot_shap_bar(shap_exp, X_transformed_df, target_name, model_name, save_path)

        # Waterfall for 3 representative samples
        y_prob = model.predict_proba(X_test)[:, 1]
        sorted_idx = np.argsort(y_prob)
        for idx in [sorted_idx[0], sorted_idx[len(sorted_idx) // 2], sorted_idx[-1]]:
            plot_shap_waterfall(shap_exp, int(idx), target_name, model_name, save_path)

        # Dependence plots
        shap_vals_array = shap_exp.values if hasattr(shap_exp, "values") else shap_exp
        for feat, interact in dependence_pairs:
            if feat in transformed_feature_names and interact in transformed_feature_names:
                plot_shap_dependence(
                    shap_vals_array, feat, X_transformed_df,
                    interact, target_name, model_name, save_path,
                )

    # Rank biomarkers using tree models only (more reliable SHAP estimates)
    tree_shap = {k: v for k, v in shap_values_dict.items() if k in ("random_forest", "xgboost")}
    if not tree_shap:
        tree_shap = shap_values_dict

    # Need aligned feature names for tree SHAP
    first_key = next(iter(tree_shap))
    if hasattr(models[first_key], "named_steps"):
        try:
            fn = list(models[first_key].named_steps["preprocessor"].get_feature_names_out())
        except Exception:  # noqa: BLE001
            fn = feature_names
    else:
        fn = feature_names

    return rank_biomarkers(tree_shap, fn, target_name, save_path)
