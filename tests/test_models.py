"""Tests for evaluation, statistical tests and model pipelines (run with:  pytest -q).

These use small synthetic data with known answers, so they do not need the
NEED file and run in a few seconds.
"""
import numpy as np
import pandas as pd
import pytest

from src.evaluate import back_transform, group_metrics, metrics, smearing_factor
from src.models import MODEL_NAMES, make_pipeline
from src.stats_tests import corrected_t_h1, spearman_h3, wilcoxon_h1


def test_smearing_and_back_transform():
    y = np.log(np.array([100.0, 200.0, 400.0]))
    y_hat = y - np.log(2)                       # every prediction is half the true value
    s = smearing_factor(y, y_hat)
    assert s == pytest.approx(2.0)
    assert np.allclose(back_transform(y_hat, s), np.exp(y))


def test_metrics_known_values():
    m = metrics([100, 200, 300], [110, 190, 300])
    assert m["MAE"] == pytest.approx(20 / 3)
    assert m["RMSE"] == pytest.approx(np.sqrt(200 / 3))
    assert metrics([1, 2, 3], [1, 2, 3])["R2"] == pytest.approx(1.0)


def test_group_metrics_counts():
    g = group_metrics([10, 20, 30, 40], [12, 18, 33, 37], pd.Series(["a", "a", "b", "b"]))
    assert set(g["group"]) == {"a", "b"}
    assert g["n"].sum() == 4


def test_wilcoxon_detects_consistent_improvement():
    d = np.full(25, 10.0) + np.linspace(-1, 1, 25)
    assert wilcoxon_h1(d)["p_value"] < 0.001
    assert wilcoxon_h1(-d)["p_value"] > 0.99


def test_corrected_t_is_more_conservative():
    rng = np.random.default_rng(0)
    d = rng.normal(2, 5, 25)
    naive_se = d.std(ddof=1) / np.sqrt(25)
    corrected = corrected_t_h1(d, n_train=800, n_test=200)
    assert abs(corrected["t"]) < abs(d.mean() / naive_se)


def test_spearman_identical_and_reversed():
    a = pd.Series([5, 4, 3, 2, 1], index=list("abcde"))
    assert spearman_h3(a, a)["rho"] == pytest.approx(1.0)
    assert spearman_h3(a, -a)["rho"] == pytest.approx(-1.0)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_pipelines_fit_and_predict(name):
    rng = np.random.default_rng(1)
    n = 300
    X = pd.DataFrame({
        "PROP_TYPE": rng.choice(["Flat", "Detached", "Mid terrace"], n),
        "REGION": rng.choice(["London", "Wales"], n),
        "CONSERVATORY": rng.choice(["Yes", "No", "Unknown"], n),
        "FLOOR_AREA_BAND": rng.integers(1, 6, n),
        "LI_FLAG": rng.integers(0, 2, n),
    })
    y = 8 + 0.3 * X["FLOOR_AREA_BAND"] + rng.normal(0, 0.1, n)
    pipe = make_pipeline(name, X)
    if name != "Linear Regression":
        pipe.set_params(model__n_estimators=50)
    pred = pipe.fit(X, y).predict(X)
    assert np.isfinite(pred).all()
    assert np.corrcoef(pred, y)[0, 1] > 0.8     # learns the floor-area signal
