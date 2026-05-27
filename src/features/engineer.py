"""Feature engineering: compute derived clinical features."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_fsh_lh_ratio(df: pd.DataFrame) -> pd.Series:
    """
    FSH / LH ratio.

    NHANES uses LBXLUH for LH (not LBXLH).
    Clinical interpretation:
      < 1 → suggests PCOS (relatively higher LH)
      > 2 → suggests diminished ovarian reserve
    """
    lh_col = "LBXLUH" if "LBXLUH" in df.columns else "LBXLH"
    return (df["LBXFSH"] / df[lh_col]).rename("fsh_lh_ratio")


def compute_free_androgen_index(df: pd.DataFrame) -> pd.Series:
    """
    Free Androgen Index = (Testosterone_nmol_L / SHBG_nmol_L) × 100.

    FAI > 5 in women is considered elevated (PCOS range).
    NHANES LBXTST is in ng/dL; must convert to nmol/L (÷ 28.842) before dividing by SHBG.
    LBXSHBG is already in nmol/L.
    """
    tst_nmol_l = df["LBXTST"] / 28.842
    return ((tst_nmol_l / df["LBXSHBG"]) * 100).rename("free_androgen_index")


def compute_t3_t4_ratio(df: pd.DataFrame) -> pd.Series:
    """
    Free T3 / Free T4 ratio.

    Reflects thyroid hormone conversion efficiency.
    Note: LBXFT3 is in pg/mL; LBXFT4 is in ng/dL.
    The ratio has units pg/mL per ng/dL and is used as a relative marker only.
    """
    return (df["LBXFT3"] / df["LBXFT4"]).rename("t3_t4_ratio")


def compute_homa_ir(df: pd.DataFrame) -> pd.Series:
    """
    HOMA-IR = (Fasting Glucose × Fasting Insulin) / 405.

    HOMA-IR > 2.5 indicates insulin resistance.
    Requires glucose in mg/dL and insulin in µIU/mL (NHANES standard units).
    """
    return ((df["LBXGLU"] * df["LBXIN"]) / 405).rename("homa_ir")


def compute_bmi_category(df: pd.DataFrame) -> pd.Series:
    """
    WHO BMI categories from BMXBMI:
      0 = underweight  (<18.5)
      1 = normal       (18.5–24.9)
      2 = overweight   (25.0–29.9)
      3 = obese        (≥30.0)
    """
    return pd.cut(
        df["BMXBMI"],
        bins=[-np.inf, 18.5, 25.0, 30.0, np.inf],
        labels=[0, 1, 2, 3],
        right=False,
    ).astype("Int64").rename("bmi_category")


def compute_menarche_category(df: pd.DataFrame) -> pd.Series:
    """
    Age at first menstrual period (RHQ010) grouped into:
      0 = early  (<11)
      1 = normal (11–14)
      2 = late   (>14)
    """
    col = "RHQ010"
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, name="menarche_category")
    return pd.cut(
        df[col],
        bins=[-np.inf, 11.0, 14.0, np.inf],
        labels=[0, 1, 2],
        right=False,
    ).astype("Int64").rename("menarche_category")


def compute_waist_bmi_ratio(df: pd.DataFrame) -> pd.Series:
    """Waist circumference / BMI — proxy for central adiposity."""
    return (df["BMXWAIST"] / df["BMXBMI"]).rename("waist_bmi_ratio")


def compute_metabolic_risk_score(df: pd.DataFrame) -> pd.Series:
    """
    Composite metabolic risk score (0–4) based on NCEP-ATP III criteria:
      +1 if BMI ≥ 30 (obese)
      +1 if HOMA-IR > 2.5 (insulin resistant)
      +1 if waist circumference ≥ 88 cm (abdominal obesity threshold for women)
      +1 if fasting glucose ≥ 100 mg/dL (impaired fasting glucose threshold)
    """
    score = pd.Series(0, index=df.index, dtype="Int64")
    if "BMXBMI" in df.columns:
        score += (df["BMXBMI"] >= 30).astype("Int64")
    if "homa_ir" in df.columns:
        score += (df["homa_ir"] > 2.5).astype("Int64")
    if "BMXWAIST" in df.columns:
        score += (df["BMXWAIST"] >= 88).astype("Int64")
    if "LBXGLU" in df.columns:
        score += (df["LBXGLU"] >= 100).astype("Int64")
    return score.rename("metabolic_risk_score")


def compute_pregnancy_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive pregnancy history features from NHANES RHQ columns.

    Column mapping (verified against NHANES codebook):
      RHQ131 — "Ever been pregnant?" (1=Yes, 2=No) → ever_pregnant binary
      RHQ160 — "How many times been pregnant?" (count) → n_pregnancies (capped)
      RHQ171 — "How many deliveries were live births?" (count) → prior_live_birth flag
    """
    result = pd.DataFrame(index=df.index)

    if "RHQ131" in df.columns:
        result["ever_pregnant"] = (df["RHQ131"] == 1).astype("Int64")
        result.loc[df["RHQ131"].isna(), "ever_pregnant"] = pd.NA

    if "RHQ160" in df.columns:
        cap = df["RHQ160"].quantile(0.99)
        result["n_pregnancies"] = df["RHQ160"].clip(upper=cap)

    if "RHQ171" in df.columns:
        result["prior_live_birth"] = (df["RHQ171"] >= 1).astype("Int64")
        result.loc[df["RHQ171"].isna(), "prior_live_birth"] = pd.NA

    return result


def add_normalized_survey_weight(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Add cycle-normalized exam weight column (WTMEC2YR_norm).

    Normalizing within cycle allows comparison across cycles while
    preserving relative sampling probabilities.
    """
    weight_col = config["survey_weights"]["weight_column"]
    df = df.copy()
    if weight_col in df.columns and "NHANES_CYCLE" in df.columns:
        df["WTMEC2YR_norm"] = df.groupby("NHANES_CYCLE")[weight_col].transform(
            lambda s: s / s.mean()
        )
    return df


def engineer_all_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Compute all derived features and append as new columns.

    Saves the result to data/processed/features.parquet.
    Returns the enriched DataFrame.
    """
    df = df.copy()
    before_cols = df.shape[1]

    # Hormone-derived features
    lh_col = "LBXLUH" if "LBXLUH" in df.columns else "LBXLH"
    if "LBXFSH" in df.columns and lh_col in df.columns:
        df["fsh_lh_ratio"] = compute_fsh_lh_ratio(df)

    if {"LBXTST", "LBXSHBG"}.issubset(df.columns):
        df["free_androgen_index"] = compute_free_androgen_index(df)

    if {"LBXFT3", "LBXFT4"}.issubset(df.columns):
        df["t3_t4_ratio"] = compute_t3_t4_ratio(df)

    if {"LBXGLU", "LBXIN"}.issubset(df.columns):
        df["homa_ir"] = compute_homa_ir(df)

    # Anthropometric features
    if "BMXBMI" in df.columns:
        df["bmi_category"] = compute_bmi_category(df)

    df["menarche_category"] = compute_menarche_category(df)

    if {"BMXWAIST", "BMXBMI"}.issubset(df.columns):
        df["waist_bmi_ratio"] = compute_waist_bmi_ratio(df)

    # Metabolic composite (requires homa_ir computed above)
    df["metabolic_risk_score"] = compute_metabolic_risk_score(df)

    # Pregnancy history
    preg_features = compute_pregnancy_history_features(df)
    for col, series in preg_features.items():
        df[col] = series

    # Survey weight normalization
    df = add_normalized_survey_weight(df, config)

    logger.info(
        "engineer_all_features: added %d columns (%d → %d total)",
        df.shape[1] - before_cols,
        before_cols,
        df.shape[1],
    )

    processed_dir = Path(config["paths"]["data_processed"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(processed_dir / "features.parquet", index=False)
    logger.info("Saved features.parquet (%d rows × %d cols)", *df.shape)

    return df
