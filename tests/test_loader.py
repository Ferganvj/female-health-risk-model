"""Unit tests for src/data/loader.py."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.loader import get_component_columns, load_cycle, read_xpt


@pytest.fixture()
def tmp_xpt(tmp_path: Path) -> Path:
    """Write a minimal XPT file using pyreadstat and return its path."""
    pyreadstat = pytest.importorskip("pyreadstat")
    df = pd.DataFrame({"seqn": [1, 2, 3], "value": [10.0, 20.0, 30.0]})
    out = tmp_path / "TEST.XPT"
    pyreadstat.write_xport(df, str(out))
    return out


def test_read_xpt_returns_dataframe(tmp_xpt: Path) -> None:
    df = read_xpt(tmp_xpt)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 3


def test_read_xpt_normalizes_column_names(tmp_xpt: Path) -> None:
    df = read_xpt(tmp_xpt)
    for col in df.columns:
        assert col == col.upper().strip(), f"Column not normalized: {col}"


def test_read_xpt_missing_file_returns_empty() -> None:
    df = read_xpt(Path("/tmp/nonexistent_totally_fake_file.XPT"))
    assert isinstance(df, pd.DataFrame)
    assert df.empty


def test_load_cycle_attaches_nhanes_cycle(tmp_path: Path) -> None:
    pyreadstat = pytest.importorskip("pyreadstat")
    cycle_dir = tmp_path / "2015-2016"
    cycle_dir.mkdir()
    df = pd.DataFrame({"SEQN": [1, 2], "RIDAGEYR": [25.0, 30.0], "RIAGENDR": [2.0, 2.0]})
    pyreadstat.write_xport(df, str(cycle_dir / "DEMO_I.XPT"))

    cycle_cfg = {
        "base_url": "http://example.com",
        "files": {"DEMO": "DEMO_I.XPT"},
    }
    result = load_cycle("2015-2016", tmp_path, cycle_cfg)

    assert "DEMO" in result
    assert "NHANES_CYCLE" in result["DEMO"].columns
    assert (result["DEMO"]["NHANES_CYCLE"] == "2015-2016").all()


def test_load_cycle_skips_missing_file(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    import logging

    cycle_cfg = {
        "base_url": "http://example.com",
        "files": {"DEMO": "MISSING.XPT"},
    }
    with caplog.at_level(logging.WARNING, logger="src.data.loader"):
        result = load_cycle("2015-2016", tmp_path, cycle_cfg)

    assert "DEMO" not in result
    assert any("not found" in r.message.lower() for r in caplog.records)


def test_get_component_columns() -> None:
    dfs = {
        ("2015-2016", "DEMO"): pd.DataFrame({"SEQN": [1], "AGE": [25]}),
        ("2017-2020", "DEMO"): pd.DataFrame({"SEQN": [2], "AGE": [26], "SEX": [2]}),
        ("2015-2016", "BMX"): pd.DataFrame({"SEQN": [1], "BMI": [22.0]}),
    }
    cols = get_component_columns(dfs, "DEMO")
    assert "AGE" in cols
    assert "SEX" in cols
    assert "BMI" not in cols
