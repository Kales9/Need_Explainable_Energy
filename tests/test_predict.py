"""Tests for single-home predictions, prediction intervals and the app (run with:  pytest -q)."""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.predict import METADATA, coverage, make_input, predict_home, residual_quantiles
from tests.test_explain import _bundle_and_data


def test_make_input_orders_columns_and_rejects_missing():
    features = ["FLOOR_AREA_BAND", "PROP_TYPE"]
    X = make_input({"PROP_TYPE": "Flat", "FLOOR_AREA_BAND": 2, "EXTRA": 1}, features)
    assert list(X.columns) == features and len(X) == 1
    with pytest.raises(ValueError):
        make_input({"PROP_TYPE": "Flat"}, features)


def test_prediction_interval_and_explanation():
    bundle, X, E = _bundle_and_data()
    q_low, q_high = residual_quantiles(bundle, X, np.log(E))
    assert q_low < 0 < q_high
    result = predict_home(bundle, {"q_low": q_low, "q_high": q_high}, X.iloc[[0]])
    assert result["low"] < result["prediction"] < result["high"]
    assert np.isclose(result["phi_0"] + result["effects"]["phi"].sum(), result["log_prediction"], atol=1e-6)
    assert result["effects"]["phi"].abs().is_monotonic_decreasing


def test_coverage_counts_homes_inside_interval():
    E = np.array([90.0, 100.0, 200.0])
    assert coverage(E, np.log([100.0, 100.0, 100.0]), np.log(0.8), np.log(1.2)) == pytest.approx(2 / 3)


@pytest.mark.skipif(not METADATA.exists(), reason="run python -m src.predict first")
def test_app_runs_and_predicts():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(config.ROOT / "app" / "app.py"), default_timeout=120).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    shown = " ".join(m.value for m in at.markdown)
    assert "Gas per year" in shown and "Electricity per year" in shown
    for section in ["Insights", "About"]:
        at.radio(key="section").set_value(section).run()
        assert not at.exception
    at.button(key="home").click().run()
    assert not at.exception
    assert "Welcome" in " ".join(m.value for m in at.markdown)
