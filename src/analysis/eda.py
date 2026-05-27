"""Exploratory data analysis visualizations."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

_DPI = 150
_PALETTE = {"control": "#4C72B0", "case": "#DD8452"}


def _save(fig: plt.Figure, path: Path, name: str) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    out = path / name
    fig.savefig(out, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", out)


def plot_target_prevalence(
    df: pd.DataFrame,
    target_cols: list[str],
    save_path: Path,
) -> None:
    """Bar charts of class balance for each target variable."""
    n = len(target_cols)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, col in zip(axes, target_cols):
        if col not in df.columns:
            ax.set_title(f"{col} (not found)")
            continue
        counts = df[col].value_counts(dropna=True).sort_index()
        pcts = counts / counts.sum() * 100
        bars = ax.bar(
            ["No (0)", "Yes (1)"],
            counts.values,
            color=[_PALETTE["control"], _PALETTE["case"]],
            edgecolor="black",
            linewidth=0.5,
        )
        for bar, pct in zip(bars, pcts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 5,
                f"{pct:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_title(col.replace("_", " ").title(), fontsize=11)
        ax.set_ylabel("Count")
        ax.set_ylim(0, counts.max() * 1.15)

    fig.suptitle("Target Variable Prevalence", fontsize=13, y=1.02)
    _save(fig, save_path, "target_prevalence.png")


def plot_hormone_distributions(
    df: pd.DataFrame,
    hormone_cols: list[str],
    target_col: str,
    save_path: Path,
) -> None:
    """KDE plots for each hormone, overlaid by case (1) vs control (0)."""
    available = [c for c in hormone_cols if c in df.columns]
    if not available or target_col not in df.columns:
        logger.warning("Missing columns for hormone distribution plot")
        return

    n_cols = 3
    n_rows = int(np.ceil(len(available) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.5 * n_rows))
    axes = axes.flatten()

    for i, col in enumerate(available):
        ax = axes[i]
        for label, group_df in df.groupby(target_col):
            vals = group_df[col].dropna()
            sns.kdeplot(vals, ax=ax, label=f"{'Case' if label == 1 else 'Control'}", fill=True, alpha=0.3)
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("")
        ax.legend(fontsize=7)

    for j in range(len(available), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"Hormone Distributions by {target_col}", fontsize=12)
    fig.tight_layout()
    _save(fig, save_path, f"hormone_distributions_{target_col}.png")


def plot_correlation_heatmap(
    df: pd.DataFrame,
    feature_cols: list[str],
    save_path: Path,
) -> None:
    """Pearson correlation heatmap for numeric features."""
    available = [c for c in feature_cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if not available:
        logger.warning("No numeric columns available for correlation heatmap")
        return

    corr = df[available].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(max(10, len(available) * 0.6), max(8, len(available) * 0.5)))
    sns.heatmap(
        corr,
        mask=mask,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        ax=ax,
        linewidths=0.3,
        annot=len(available) <= 20,
        fmt=".2f",
        annot_kws={"size": 7},
    )
    ax.set_title("Feature Correlation Matrix", fontsize=12)
    fig.tight_layout()
    _save(fig, save_path, "correlation_heatmap.png")


def plot_missingness_matrix(df: pd.DataFrame, save_path: Path) -> None:
    """Visualize missing data patterns using missingno."""
    try:
        import missingno as msno  # noqa: PLC0415
    except ImportError:
        logger.warning("missingno not installed; skipping missingness matrix")
        return

    fig, ax = plt.subplots(figsize=(14, 6))
    msno.matrix(df, ax=ax, sparkline=False, fontsize=8)
    ax.set_title("Missingness Matrix", fontsize=12)
    _save(fig, save_path, "missingness_matrix.png")


def plot_age_distribution(df: pd.DataFrame, save_path: Path) -> None:
    """Histogram of age distribution within the cohort."""
    col = "RIDAGEYR"
    if col not in df.columns:
        logger.warning("RIDAGEYR not found")
        return

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(df[col].dropna(), bins=9, range=(23.5, 32.5), color="#4C72B0", edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Count")
    ax.set_title("Cohort Age Distribution")
    ax.set_xticks(range(24, 33))
    _save(fig, save_path, "age_distribution.png")


def plot_bmi_by_target(
    df: pd.DataFrame,
    target_col: str,
    save_path: Path,
) -> None:
    """Violin plot of BMI distribution split by target variable."""
    if "BMXBMI" not in df.columns or target_col not in df.columns:
        logger.warning("Missing BMXBMI or %s for BMI plot", target_col)
        return

    plot_df = df[["BMXBMI", target_col]].dropna()
    plot_df[target_col] = plot_df[target_col].map({0: "No", 1: "Yes"})

    fig, ax = plt.subplots(figsize=(5, 5))
    sns.violinplot(
        data=plot_df,
        x=target_col,
        y="BMXBMI",
        palette=[_PALETTE["control"], _PALETTE["case"]],
        inner="box",
        ax=ax,
    )
    ax.set_title(f"BMI by {target_col.replace('_', ' ').title()}")
    ax.set_xlabel(target_col.replace("_", " ").title())
    ax.set_ylabel("BMI (kg/m²)")
    _save(fig, save_path, f"bmi_by_{target_col}.png")


def plot_pairplot_hormones(
    df: pd.DataFrame,
    hormone_cols: list[str],
    target_col: str,
    save_path: Path,
) -> None:
    """Pairplot of key hormones coloured by target variable (max 6 features)."""
    available = [c for c in hormone_cols[:6] if c in df.columns]
    if not available or target_col not in df.columns:
        logger.warning("Missing columns for pairplot")
        return

    plot_df = df[available + [target_col]].dropna()
    plot_df[target_col] = plot_df[target_col].map({0: "Control", 1: "Case"})

    g = sns.pairplot(
        plot_df,
        hue=target_col,
        palette={"Control": _PALETTE["control"], "Case": _PALETTE["case"]},
        plot_kws={"alpha": 0.4, "s": 15},
        diag_kind="kde",
    )
    g.fig.suptitle(f"Hormone Pairplot — {target_col}", y=1.01)
    _save(g.fig, save_path, f"hormone_pairplot_{target_col}.png")
