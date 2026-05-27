"""Merge NHANES components and apply cohort filter."""

import logging
from pathlib import Path

import pandas as pd

from src.data.loader import load_all_cycles

logger = logging.getLogger(__name__)

_SEQN = "SEQN"


def merge_cycle(cycle_dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Left-join all components onto DEMO for one cycle using SEQN.

    Non-SEQN columns duplicated across components get suffixed with the
    component name to prevent collisions.
    """
    if "DEMO" not in cycle_dfs:
        logger.error("DEMO component missing — cannot merge cycle")
        return pd.DataFrame()

    base = cycle_dfs["DEMO"].copy()
    base_cols = set(base.columns)

    for component, df in cycle_dfs.items():
        if component == "DEMO":
            continue

        # Identify columns that would collide (excluding SEQN and NHANES_CYCLE)
        overlap = (set(df.columns) - {_SEQN, "NHANES_CYCLE"}) & base_cols
        rename_map = {col: f"{col}_{component}" for col in overlap}
        df_renamed = df.drop(columns=["NHANES_CYCLE"], errors="ignore").rename(
            columns=rename_map
        )

        base = base.merge(df_renamed, on=_SEQN, how="left")
        base_cols = set(base.columns)

    return base


def stack_cycles(merged_cycle_list: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate per-cycle merged DataFrames, filling absent columns with NaN."""
    combined = pd.concat(merged_cycle_list, axis=0, ignore_index=True)
    logger.info("Stacked cycles: %d total rows", len(combined))
    return combined


def apply_cohort_filter(
    df: pd.DataFrame,
    sex_col: str,
    sex_female_code: int,
    age_col: str,
    age_min: int,
    age_max: int,
) -> pd.DataFrame:
    """Filter to female participants within the target age range."""
    before = len(df)
    mask = (df[sex_col] == sex_female_code) & df[age_col].between(age_min, age_max)
    filtered = df[mask].copy()
    logger.info(
        "Cohort filter: %d → %d rows (female, age %d–%d)",
        before,
        len(filtered),
        age_min,
        age_max,
    )
    return filtered


def deduplicate_seqn(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate SEQN rows, keeping the first occurrence."""
    n_dupes = df.duplicated(subset=[_SEQN]).sum()
    if n_dupes:
        logger.warning("Removing %d duplicate SEQN rows", n_dupes)
    return df.drop_duplicates(subset=[_SEQN], keep="first").reset_index(drop=True)


def build_merged_dataset(config: dict, processed_dir: Path) -> pd.DataFrame:
    """
    Full pipeline: load → merge per cycle → stack → filter → deduplicate.

    Saves:
      processed_dir/merged_raw.parquet   (pre-filter)
      processed_dir/cohort.parquet       (post-filter)

    Returns the cohort DataFrame.
    """
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    all_dfs = load_all_cycles(config)
    cohort_cfg = config["cohort"]

    merged_cycles = []
    for cycle in config["nhanes"]["cycles"]:
        cycle_dfs = {
            comp: df
            for (cyc, comp), df in all_dfs.items()
            if cyc == cycle
        }
        merged = merge_cycle(cycle_dfs)
        if not merged.empty:
            merged_cycles.append(merged)

    if not merged_cycles:
        raise RuntimeError("No cycles merged — check raw data directory")

    combined = stack_cycles(merged_cycles)
    combined.to_parquet(processed_dir / "merged_raw.parquet", index=False)
    logger.info("Saved merged_raw.parquet (%d rows)", len(combined))

    cohort = apply_cohort_filter(
        combined,
        sex_col=cohort_cfg["sex_column"],
        sex_female_code=cohort_cfg["sex_female_code"],
        age_col=cohort_cfg["age_column"],
        age_min=cohort_cfg["age_min"],
        age_max=cohort_cfg["age_max"],
    )
    cohort = deduplicate_seqn(cohort)
    cohort.to_parquet(processed_dir / "cohort.parquet", index=False)
    logger.info("Saved cohort.parquet (%d rows)", len(cohort))

    return cohort
