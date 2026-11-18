"""Tests for the explainability functions (run with:  pytest -q).

A small LightGBM pipeline is trained on synthetic data with a known structure,
so the tests do not need the NEED file.
"""
import numpy as np
import pandas as pd

from src.explain import describe, global_importance, permutation_importance, shap_values
from src.models import make_pipeline
from src.stats_tests import spearman_h3


def _bundle_and_data(n=600):
    rng = np.random.default_rng(3)
    X = pd.DataFrame({
        "FLOOR_AREA_BAND": rng.integers(1, 6, n),          # strong effect
        "PROP_TYPE": rng.choice(["Flat", "Detached", "Mid terrace"], n),
        "REGION": rng.choice(["London", "Wales"], n),
        "CONSERVATORY": rng.choice(["Yes", "No", "Unknown"], n),
        "PV_FLAG": rng.integers(0, 2, n),                   # no effect
    })
    y = 8 + 0.4 * X["FLOOR_AREA_BAND"] + 0.2 * (X["PROP_TYPE"] == "Detached") + rng.normal(0, 0.05, n)
    pipe = make_pipeline("LightGBM", X).set_params(model__n_estimators=100)
    pipe.fit(X, y)
    return {"model": pipe, "smearing": 1.0}, X, np.exp(y)


def test_shap_values_add_up_to_prediction():
    bundle, X, _ = _bundle_and_data()
    phi, base = shap_values(bundle, X)
    assert list(phi.columns) == list(X.columns)          # one column per original characteristic
    assert np.allclose(base + phi.sum(axis=1), bundle["model"].predict(X), atol=1e-6)


def test_importance_identifies_true_driver():
    bundle, X, E = _bundle_and_data()
    phi, _ = shap_values(bundle, X)
    imp = global_importance(phi, n_boot=50)
    perm = permutation_importance(bundle, X, E, repeats=3)
    assert imp.iloc[0]["feature"] == "FLOOR_AREA_BAND"
    assert perm.iloc[0]["feature"] == "FLOOR_AREA_BAND"
    rho = spearman_h3(imp.set_index("feature")["mean_abs_shap"], perm.set_index("feature")["PI_kWh"])["rho"]
    assert rho > 0.5


def test_describe_labels():
    assert describe("PROP_AGE_BAND", 4) == "Property age: 2000 or later"
    assert describe("PROP_TYPE", "Flat") == "Property type: Flat"
