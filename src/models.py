"""Model definitions and hyperparameter tuning.

Implements Section 5 of docs/mathematical_framework.md. Every model is a
scikit-learn Pipeline (encoding + regressor) trained on y = ln(E), so that the
same object can be cross-validated, saved and reused by the Streamlit app.
"""
from __future__ import annotations

from lightgbm import LGBMRegressor
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src import config
from src.features import build_preprocessor

MODEL_NAMES = ["Linear Regression", "Random Forest", "XGBoost", "LightGBM"]

# Search spaces for randomised search (Framework, Section 5.4)
SEARCH_SPACES = {
    "Random Forest": {
        "model__n_estimators": randint(200, 501),
        "model__max_depth": [None, 10, 15, 20, 25],
        "model__min_samples_leaf": randint(1, 31),
        "model__max_features": [0.3, 0.5, 0.7, 1.0],
    },
    "XGBoost": {
        "model__n_estimators": randint(200, 1001),
        "model__learning_rate": loguniform(0.01, 0.2),        # eta
        "model__max_depth": randint(3, 9),
        "model__min_child_weight": randint(1, 31),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.6, 0.4),
        "model__reg_lambda": loguniform(0.1, 10),             # lambda in Omega(h)
        "model__gamma": uniform(0, 0.5),                      # gamma in Omega(h)
    },
    "LightGBM": {
        "model__n_estimators": randint(200, 1001),
        "model__learning_rate": loguniform(0.01, 0.2),
        "model__num_leaves": randint(15, 128),
        "model__min_child_samples": randint(10, 101),
        "model__subsample": uniform(0.6, 0.4),
        "model__subsample_freq": [1],
        "model__colsample_bytree": uniform(0.6, 0.4),
        "model__reg_lambda": loguniform(0.1, 10),
    },
}


def _regressor(name: str):
    rs = config.RANDOM_STATE
    if name == "Linear Regression":
        return LinearRegression()
    if name == "Random Forest":
        return RandomForestRegressor(random_state=rs, n_jobs=-1)
    if name == "XGBoost":
        return XGBRegressor(random_state=rs, n_jobs=-1, tree_method="hist", verbosity=0)
    if name == "LightGBM":
        return LGBMRegressor(random_state=rs, n_jobs=-1, verbose=-1)
    raise ValueError(name)


def make_pipeline(name: str, X) -> Pipeline:
    """Encoding (Framework, Section 4) followed by the regressor."""
    return Pipeline([("prep", build_preprocessor(X)), ("model", _regressor(name))])


def tune(name: str, X_train, y_train, n_iter: int = config.N_SEARCH_ITER):
    """Randomised search with K-fold CV on the training set only.

    theta* = argmin (1/K) sum_k MAE_k(theta), with MAE measured on the log
    scale (a relative error), so that large and small homes count equally
    during tuning. Linear Regression has no hyperparameters and is only fitted.
    """
    pipe = make_pipeline(name, X_train)
    if name not in SEARCH_SPACES:
        return pipe.fit(X_train, y_train), {}
    search = RandomizedSearchCV(
        pipe, SEARCH_SPACES[name], n_iter=n_iter,
        scoring="neg_mean_absolute_error",
        cv=KFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE),
        random_state=config.RANDOM_STATE, n_jobs=1, refit=True,
    )
    search.fit(X_train, y_train)
    params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    return search.best_estimator_, params
