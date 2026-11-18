"""Tests for data preparation (run with:  pytest -q).

They check the rules stated in docs/mathematical_framework.md, Sections 2-4.
The tests are skipped if the raw NEED file has not been downloaded.
"""
import numpy as np
import pytest

from src import config
from src.data_prep import load_raw, outlier_mask, prepare
from src.features import build_preprocessor, feature_groups, split_xy

pytestmark = pytest.mark.skipif(not config.RAW_DATA.exists(), reason="raw NEED data not downloaded")


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.mark.parametrize("target,low,high", [("gas", 1_000, 50_000), ("electricity", 500, 25_000)])
def test_only_valid_records_within_published_limits(raw, target, low, high):
    table, counts = prepare(raw, target)
    cons_col, flag_col = config.TARGETS[target]
    assert counts["kept"] == (raw[flag_col] == "V").sum()
    assert table["consumption_kwh"].between(low, high).all()


def test_no_missing_features(raw):
    table, _ = prepare(raw, "gas")
    assert table.notna().all().all()


def test_engineered_values_in_range(raw):
    table, _ = prepare(raw, "electricity")
    assert set(table["IMD_BAND"].unique()) <= {1, 2, 3, 4, 5}
    assert set(table["EPC_SCORE"].unique()) <= {1, 2, 3, 4, 5}
    assert set(table["CONSERVATORY"].unique()) <= {"Yes", "No", "Unknown"}
    assert table["REGION"].nunique() == 10


def test_gas_model_drops_constant_fuel_flag(raw):
    table, _ = prepare(raw, "gas")
    assert "MAIN_HEAT_FUEL_GAS" not in table.columns


def test_log_target_and_encoding(raw):
    table, _ = prepare(raw, "gas")
    X, y, E = split_xy(table)
    assert np.allclose(np.exp(y), E)
    pre = build_preprocessor(X).fit(X)
    names = pre.get_feature_names_out()
    groups = feature_groups(names, X.columns)
    assert set(groups.values()) == set(X.columns)   # every encoded column maps back


def test_outlier_rule(raw):
    table, _ = prepare(raw, "gas")
    mild = outlier_mask(table["consumption_kwh"], 1.5)
    extreme = outlier_mask(table["consumption_kwh"], 3.0)
    assert 0 < mild.mean() < 0.05          # a small share of homes is flagged
    assert extreme.sum() <= mild.sum()     # stricter rule flags no more homes
