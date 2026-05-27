"""Survey-weighted descriptive statistics and hypothesis tests."""

import logging

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

logger = logging.getLogger(__name__)


def weighted_mean_std(
    df: pd.DataFrame,
    col: str,
    weight_col: str,
) -> tuple[float, float]:
    """Return weighted mean and standard deviation."""
    valid = df[[col, weight_col]].dropna()
    if valid.empty:
        return (np.nan, np.nan)
    w = valid[weight_col].values
    x = valid[col].values
    mean = np.average(x, weights=w)
    variance = np.average((x - mean) ** 2, weights=w)
    return float(mean), float(np.sqrt(variance))


def weighted_prevalence_table(
    df: pd.DataFrame,
    feature_cols: list[str],
    weight_col: str,
    target_col: str,
) -> pd.DataFrame:
    """
    Publication-style Table 1: weighted mean (SD) by target group.

    Returns a DataFrame with rows = features, columns = [overall, case, control].
    """
    records = []
    for col in feature_cols:
        if col not in df.columns or col == target_col:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue

        row = {"feature": col}
        for label, grp in [("overall", df), ("case", df[df[target_col] == 1]), ("control", df[df[target_col] == 0])]:
            m, s = weighted_mean_std(grp, col, weight_col)
            row[label] = f"{m:.2f} ({s:.2f})" if not np.isnan(m) else "—"
        records.append(row)

    return pd.DataFrame(records).set_index("feature")


def chi_square_categorical(
    df: pd.DataFrame,
    cat_col: str,
    target_col: str,
) -> dict:
    """
    Chi-square test of independence between a categorical feature and the target.

    Returns statistic, p_value, degrees of freedom, and Cramér's V effect size.
    """
    if cat_col not in df.columns or target_col not in df.columns:
        return {"statistic": np.nan, "p_value": np.nan, "dof": np.nan, "cramers_v": np.nan}

    contingency = pd.crosstab(df[cat_col], df[target_col])
    chi2, p, dof, _ = stats.chi2_contingency(contingency)
    n = contingency.values.sum()
    min_dim = min(contingency.shape) - 1
    cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 and n > 0 else np.nan
    return {"statistic": chi2, "p_value": p, "dof": dof, "cramers_v": cramers_v}


def mann_whitney_continuous(
    df: pd.DataFrame,
    cont_col: str,
    target_col: str,
) -> dict:
    """
    Mann-Whitney U test comparing a continuous feature between target groups.

    Non-parametric test chosen because hormone distributions are typically
    right-skewed and normality cannot be assumed.
    Returns statistic, p_value, and effect size r = Z / sqrt(N).
    """
    if cont_col not in df.columns or target_col not in df.columns:
        return {"statistic": np.nan, "p_value": np.nan, "effect_size_r": np.nan}

    grp0 = df.loc[df[target_col] == 0, cont_col].dropna()
    grp1 = df.loc[df[target_col] == 1, cont_col].dropna()

    if len(grp0) < 2 or len(grp1) < 2:
        return {"statistic": np.nan, "p_value": np.nan, "effect_size_r": np.nan}

    result = stats.mannwhitneyu(grp0, grp1, alternative="two-sided")
    n = len(grp0) + len(grp1)
    # Convert U to Z using normal approximation for effect size
    z = (result.statistic - len(grp0) * len(grp1) / 2) / np.sqrt(
        len(grp0) * len(grp1) * (n + 1) / 12
    )
    effect_r = abs(z) / np.sqrt(n) if n > 0 else np.nan
    return {
        "statistic": result.statistic,
        "p_value": result.pvalue,
        "effect_size_r": effect_r,
    }


def run_univariate_screening(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    categorical_cols: list[str],
) -> pd.DataFrame:
    """
    Screen all features against the target with appropriate tests.

    Continuous features → Mann-Whitney U.
    Categorical features → Chi-square.
    Applies Benjamini-Hochberg FDR correction.
    Returns DataFrame sorted by FDR-corrected p-value.
    """
    records = []
    for col in feature_cols:
        if col not in df.columns or col == target_col:
            continue
        if col in categorical_cols:
            res = chi_square_categorical(df, col, target_col)
            test_type = "chi_square"
            effect = res.get("cramers_v", np.nan)
        else:
            res = mann_whitney_continuous(df, col, target_col)
            test_type = "mann_whitney"
            effect = res.get("effect_size_r", np.nan)

        records.append(
            {
                "feature": col,
                "test_type": test_type,
                "p_value": res.get("p_value", np.nan),
                "statistic": res.get("statistic", np.nan),
                "effect_size": effect,
            }
        )

    result = pd.DataFrame(records)
    valid_mask = result["p_value"].notna()

    if valid_mask.sum() > 0:
        _, p_fdr, _, _ = multipletests(
            result.loc[valid_mask, "p_value"],
            method="fdr_bh",
        )
        result.loc[valid_mask, "p_fdr"] = p_fdr
    else:
        result["p_fdr"] = np.nan

    result["significant_fdr05"] = result["p_fdr"] < 0.05
    return result.sort_values("p_fdr").reset_index(drop=True)
