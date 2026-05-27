"""Data cleaning: NHANES missing codes, outlier caps, imputation."""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# NHANES "refused" and "don't know" codes present in questionnaire columns.
# These must NOT be applied to lab/biomarker columns where these are valid numeric values.
NHANES_MISSING_CODES = frozenset({7, 9, 77, 99, 777, 999, 7777, 9999})


def replace_nhanes_missing_codes(
    df: pd.DataFrame,
    questionnaire_cols: list[str],
) -> pd.DataFrame:
    """Replace NHANES refused/don't-know codes with NaN in questionnaire columns only."""
    df = df.copy()
    for col in questionnaire_cols:
        if col not in df.columns:
            continue
        mask = df[col].isin(NHANES_MISSING_CODES)
        n_replaced = mask.sum()
        if n_replaced:
            logger.debug("Replaced %d missing-code values in %s", n_replaced, col)
        df.loc[mask, col] = np.nan
    return df


def cap_outliers_iqr(
    df: pd.DataFrame,
    cols: list[str],
    lower_pct: float = 0.01,
    upper_pct: float = 0.99,
) -> pd.DataFrame:
    """
    Winsorize numeric columns at the 1st / 99th percentile.

    IQR-based capping is intentionally avoided because hormone values at
    physiological extremes carry clinical meaning (e.g., very high testosterone
    is diagnostically relevant for PCOS/androgen excess).
    """
    df = df.copy()
    for col in cols:
        if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        lo = df[col].quantile(lower_pct)
        hi = df[col].quantile(upper_pct)
        n_capped = ((df[col] < lo) | (df[col] > hi)).sum()
        if n_capped:
            logger.debug(
                "Capped %d values in %s to [%.3f, %.3f]", n_capped, col, lo, hi
            )
        df[col] = df[col].clip(lower=lo, upper=hi)
    return df


def encode_binary_questionnaire(
    df: pd.DataFrame,
    col: str,
    yes_code: int = 1,
    no_code: int = 2,
) -> pd.Series:
    """Map NHANES binary Yes=1 / No=2 coding to 1 / 0, preserving NaN."""
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, name=col)
    mapping = {yes_code: 1, no_code: 0}
    return df[col].map(mapping)


def assess_missingness(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary of missing values per column, sorted by missing percentage."""
    total = len(df)
    missing_count = df.isna().sum()
    result = pd.DataFrame(
        {
            "column": missing_count.index,
            "missing_count": missing_count.values,
            "missing_pct": (missing_count.values / total * 100).round(2),
        }
    ).sort_values("missing_pct", ascending=False)
    result["flag_high_missing"] = result["missing_pct"] > 40
    return result.reset_index(drop=True)


def impute_missing(
    df: pd.DataFrame,
    strategy: str = "median",
    group_col: str = "NHANES_CYCLE",
    exclude_cols: list[str] | None = None,
) -> pd.DataFrame:
    """
    Impute missing values within NHANES_CYCLE groups.

    Cycle-group imputation prevents cross-contamination from different
    laboratory calibration methods used across NHANES survey waves.
    Numeric columns → median; categorical/object columns → mode.
    exclude_cols: columns to skip (e.g., target labels that must not be imputed).
    """
    df = df.copy()
    skip = set(exclude_cols or [])
    if group_col in df.columns:
        skip.add(group_col)

    numeric_cols = df.select_dtypes(include="number").columns.difference(list(skip))
    object_cols = df.select_dtypes(include=["object", "category"]).columns.difference(
        list(skip)
    )

    if group_col in df.columns:
        for col in numeric_cols:
            if strategy == "median":
                df[col] = df.groupby(group_col)[col].transform(
                    lambda s: s.fillna(s.median())
                )
            else:
                df[col] = df.groupby(group_col)[col].transform(
                    lambda s: s.fillna(s.mean())
                )
        for col in object_cols:
            df[col] = df.groupby(group_col)[col].transform(
                lambda s: s.fillna(s.mode().iloc[0] if not s.mode().empty else np.nan)
            ).infer_objects(copy=False)
    else:
        # Fallback: global imputation
        for col in numeric_cols:
            df[col] = df[col].fillna(df[col].median())
        for col in object_cols:
            mode_val = df[col].mode()
            if not mode_val.empty:
                df[col] = df[col].fillna(mode_val.iloc[0])

    return df


def clean_cohort(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Orchestrate all cleaning steps on the cohort DataFrame.

    Steps:
      1. Replace NHANES missing codes in questionnaire columns
      2. Winsorize hormone/metabolic lab columns
      3. Encode binary target variables (Yes=1, No=2 → 1/0)
      4. Impute remaining NaN within NHANES_CYCLE groups
    """
    quest_cols = config.get("questionnaire_columns", [])
    df = replace_nhanes_missing_codes(df, quest_cols)

    lab_cols = (
        config["raw_features"]["hormones"]
        + config["raw_features"]["thyroid"]
        + config["raw_features"]["metabolic"]
    )
    df = cap_outliers_iqr(df, lab_cols)

    # Encode target variables
    for target_cfg in config["targets"].values():
        src_col = target_cfg["source_column"]
        target_name = target_cfg["name"]
        encoding = target_cfg.get("encoding", "binary")
        if src_col not in df.columns:
            continue
        # Binary encoding: positive_code → 1, negative_code → 0
        yes_code = target_cfg.get("positive_code", 1)
        no_code = target_cfg.get("negative_code", 2)
        df[target_name] = encode_binary_questionnaire(
            df, src_col, yes_code=yes_code, no_code=no_code
        )

    # Exclude target columns and source columns from imputation
    target_cols = [t["name"] for t in config["targets"].values()]
    source_cols = [t["source_column"] for t in config["targets"].values()]
    df = impute_missing(df, exclude_cols=target_cols + source_cols)
    logger.info(
        "clean_cohort complete: %d rows, %d columns", df.shape[0], df.shape[1]
    )
    return df
