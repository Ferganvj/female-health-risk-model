"""Unit tests for src/data/merge.py."""

import pandas as pd
import pytest

from src.data.merge import (
    apply_cohort_filter,
    deduplicate_seqn,
    merge_cycle,
    stack_cycles,
)


@pytest.fixture()
def demo_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "SEQN": [1, 2, 3, 4, 5],
            "RIDAGEYR": [25.0, 28.0, 22.0, 30.0, 32.0],
            "RIAGENDR": [2.0, 2.0, 1.0, 2.0, 2.0],
            "NHANES_CYCLE": ["2015-2016"] * 5,
        }
    )


@pytest.fixture()
def rhq_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "SEQN": [1, 2, 4],
            "RHQ031": [1.0, 2.0, 1.0],
        }
    )


def test_merge_cycle_preserves_all_demo_rows(demo_df: pd.DataFrame, rhq_df: pd.DataFrame) -> None:
    cycle_dfs = {"DEMO": demo_df, "RHQ": rhq_df}
    merged = merge_cycle(cycle_dfs)
    assert len(merged) == len(demo_df), "All DEMO rows must survive the left-join"


def test_merge_cycle_fills_nan_for_unmatched(demo_df: pd.DataFrame, rhq_df: pd.DataFrame) -> None:
    cycle_dfs = {"DEMO": demo_df, "RHQ": rhq_df}
    merged = merge_cycle(cycle_dfs)
    # SEQNs 3 and 5 not in RHQ, so RHQ031 should be NaN for them
    missing_seqns = merged[merged["SEQN"].isin([3, 5])]["RHQ031"]
    assert missing_seqns.isna().all()


def test_merge_cycle_missing_demo_returns_empty() -> None:
    result = merge_cycle({"RHQ": pd.DataFrame({"SEQN": [1], "X": [1]})})
    assert result.empty


def test_stack_cycles_combines_rows() -> None:
    df1 = pd.DataFrame({"SEQN": [1, 2], "A": [1.0, 2.0], "NHANES_CYCLE": ["2015-2016"] * 2})
    df2 = pd.DataFrame({"SEQN": [3, 4], "B": [3.0, 4.0], "NHANES_CYCLE": ["2017-2020"] * 2})
    combined = stack_cycles([df1, df2])
    assert len(combined) == 4
    assert "A" in combined.columns
    assert "B" in combined.columns
    # Cross-cycle fill with NaN
    assert combined.loc[combined["SEQN"].isin([1, 2]), "B"].isna().all()


def test_apply_cohort_filter_correct_counts(demo_df: pd.DataFrame) -> None:
    filtered = apply_cohort_filter(
        demo_df,
        sex_col="RIAGENDR",
        sex_female_code=2,
        age_col="RIDAGEYR",
        age_min=24,
        age_max=32,
    )
    # SEQN 1 (25F), 2 (28F), 4 (30F), 5 (32F) pass; SEQN 3 (22M) fails both conditions
    assert set(filtered["SEQN"].tolist()) == {1, 2, 4, 5}


def test_deduplicate_seqn_removes_duplicates() -> None:
    df = pd.DataFrame({"SEQN": [1, 1, 2, 3], "X": [10, 20, 30, 40]})
    deduped = deduplicate_seqn(df)
    assert len(deduped) == 3
    # Keep first occurrence
    assert deduped.loc[deduped["SEQN"] == 1, "X"].values[0] == 10
