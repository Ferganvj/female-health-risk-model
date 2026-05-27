"""Load NHANES XPT files into DataFrames."""

import logging
import warnings
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def read_xpt(file_path: Path) -> pd.DataFrame:
    """
    Read a SAS XPT file into a DataFrame.

    Tries pyreadstat first (faster, handles large files); falls back to pandas.read_sas.
    All column names are normalized to uppercase.
    """
    file_path = Path(file_path)
    df = None

    try:
        import pyreadstat  # noqa: PLC0415

        df, _ = pyreadstat.read_xport(str(file_path))
    except Exception as exc:  # noqa: BLE001
        logger.debug("pyreadstat failed for %s (%s), falling back to pandas", file_path, exc)

    if df is None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df = pd.read_sas(file_path, format="xport", encoding="iso-8859-1")
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to read %s: %s", file_path, exc)
            return pd.DataFrame()

    df.columns = [c.upper().strip() for c in df.columns]
    return df


def load_cycle(
    cycle: str,
    raw_dir: Path,
    cycle_cfg: dict,
) -> dict[str, pd.DataFrame]:
    """
    Load all components for one NHANES cycle.

    Returns {component_name: DataFrame}.
    Each DataFrame has a NHANES_CYCLE column attached.
    Missing files are logged as warnings and skipped.
    """
    raw_dir = Path(raw_dir)
    cycle_dir = raw_dir / cycle
    result: dict[str, pd.DataFrame] = {}

    for component, filename in cycle_cfg["files"].items():
        file_path = cycle_dir / filename
        if not file_path.exists():
            logger.warning("File not found (skipping): %s", file_path)
            continue

        df = read_xpt(file_path)
        if df.empty:
            logger.warning("Empty DataFrame for %s / %s", cycle, component)
            continue

        df["NHANES_CYCLE"] = cycle
        result[component] = df
        logger.info("Loaded %s / %s: %d rows × %d cols", cycle, component, len(df), df.shape[1])

    return result


def load_all_cycles(config: dict) -> dict[tuple, pd.DataFrame]:
    """
    Load all NHANES cycles defined in config.

    Returns {(cycle_str, component_str): DataFrame}.
    """
    raw_dir = Path(config["paths"]["data_raw"])
    all_dfs: dict[tuple, pd.DataFrame] = {}

    for cycle, cycle_cfg in config["nhanes"]["cycles"].items():
        cycle_dfs = load_cycle(cycle, raw_dir, cycle_cfg)
        for component, df in cycle_dfs.items():
            all_dfs[(cycle, component)] = df

    logger.info("Total DataFrames loaded: %d", len(all_dfs))
    return all_dfs


def get_component_columns(
    dfs: dict[tuple, pd.DataFrame],
    component: str,
) -> set[str]:
    """Return the union of columns across all cycles for a given component."""
    cols: set[str] = set()
    for (_, comp), df in dfs.items():
        if comp == component:
            cols.update(df.columns)
    return cols
