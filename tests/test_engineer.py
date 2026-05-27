"""Unit tests for src/features/engineer.py."""

import numpy as np
import pandas as pd
import pytest

from src.features.engineer import (
    compute_bmi_category,
    compute_free_androgen_index,
    compute_fsh_lh_ratio,
    compute_homa_ir,
    compute_menarche_category,
    compute_metabolic_risk_score,
    compute_t3_t4_ratio,
    compute_waist_bmi_ratio,
)


@pytest.fixture()
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "LBXFSH": [8.0, 4.0, np.nan],
            "LBXLH": [4.0, 8.0, 5.0],
            "LBXTST": [1.5, 3.0, np.nan],
            "LBXSHBG": [30.0, 60.0, np.nan],
            "LBXFT3": [3.0, 2.5, 4.0],
            "LBXFT4": [1.2, 1.0, np.nan],
            "LBXGLU": [90.0, 105.0, 80.0],
            "LBXIN": [10.0, 15.0, 8.0],
            "BMXBMI": [17.0, 22.5, 27.0],
            "BMXWAIST": [70.0, 90.0, 85.0],
            "RHQ010": [10.0, 12.0, 16.0],
        }
    )


def test_fsh_lh_ratio(sample_df: pd.DataFrame) -> None:
    result = compute_fsh_lh_ratio(sample_df)
    assert pytest.approx(result.iloc[0]) == 2.0  # 8/4
    assert pytest.approx(result.iloc[1]) == 0.5  # 4/8
    assert np.isnan(result.iloc[2])  # NaN FSH → NaN result


def test_free_androgen_index(sample_df: pd.DataFrame) -> None:
    result = compute_free_androgen_index(sample_df)
    # FAI = (LBXTST_ng_dL / 28.842 nmol_L_per_ng_dL) / LBXSHBG_nmol_L * 100
    expected_0 = (1.5 / 28.842) / 30.0 * 100
    expected_1 = (3.0 / 28.842) / 60.0 * 100
    assert pytest.approx(result.iloc[0], rel=1e-4) == expected_0
    assert pytest.approx(result.iloc[1], rel=1e-4) == expected_1
    assert np.isnan(result.iloc[2])  # NaN inputs → NaN


def test_homa_ir(sample_df: pd.DataFrame) -> None:
    result = compute_homa_ir(sample_df)
    expected_0 = (90.0 * 10.0) / 405  # ≈ 2.222
    assert pytest.approx(result.iloc[0], rel=1e-3) == expected_0


def test_t3_t4_ratio(sample_df: pd.DataFrame) -> None:
    result = compute_t3_t4_ratio(sample_df)
    assert pytest.approx(result.iloc[0]) == 3.0 / 1.2
    assert np.isnan(result.iloc[2])


def test_bmi_category_labels(sample_df: pd.DataFrame) -> None:
    result = compute_bmi_category(sample_df)
    assert int(result.iloc[0]) == 0  # 17.0 → underweight
    assert int(result.iloc[1]) == 1  # 22.5 → normal
    assert int(result.iloc[2]) == 2  # 27.0 → overweight


def test_menarche_category_labels(sample_df: pd.DataFrame) -> None:
    result = compute_menarche_category(sample_df)
    assert int(result.iloc[0]) == 0  # 10.0 → early (<11)
    assert int(result.iloc[1]) == 1  # 12.0 → normal (11–14)
    assert int(result.iloc[2]) == 2  # 16.0 → late (>14)


def test_waist_bmi_ratio(sample_df: pd.DataFrame) -> None:
    result = compute_waist_bmi_ratio(sample_df)
    assert pytest.approx(result.iloc[0]) == 70.0 / 17.0


def test_metabolic_risk_score_range(sample_df: pd.DataFrame) -> None:
    df = sample_df.copy()
    df["homa_ir"] = compute_homa_ir(sample_df)
    result = compute_metabolic_risk_score(df)
    assert result.between(0, 4).all()


def test_metabolic_risk_score_values(sample_df: pd.DataFrame) -> None:
    df = pd.DataFrame(
        {
            "BMXBMI": [35.0],     # obese → +1
            "homa_ir": [3.0],     # >2.5 → +1
            "BMXWAIST": [92.0],   # ≥88cm → +1
            "LBXGLU": [110.0],    # ≥100 → +1
        }
    )
    result = compute_metabolic_risk_score(df)
    assert int(result.iloc[0]) == 4


def test_nan_propagation_fai() -> None:
    df = pd.DataFrame({"LBXTST": [np.nan], "LBXSHBG": [30.0]})
    result = compute_free_androgen_index(df)
    assert np.isnan(result.iloc[0])
