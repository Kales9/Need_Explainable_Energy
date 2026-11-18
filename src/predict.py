"""Predictions, prediction intervals and explanations for a single home.

Implements Section 8.3 of docs/mathematical_framework.md:
  * point prediction  E_hat = exp(y_hat) * S
  * 80% prediction interval [exp(y_hat + q_0.10), exp(y_hat + q_0.90)], where
    q are quantiles of out-of-fold log residuals on the training set
  * local SHAP explanation converted to percentage effects

Running this module prepares models/app_metadata.json for the Streamlit app
and reports the interval coverage on the test set.

Usage (from the repository root, after `python -m src.explain`):
    python -m src.predict
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, cross_val_predict

from src import config
from src.evaluate import back_transform
from src.explain import describe, load_bundle, shap_values, test_split

INTERVAL = (0.10, 0.90)
METADATA = config.MODELS_DIR / "app_metadata.json"


def residual_quantiles(bundle: dict, X_train: pd.DataFrame, y_train: pd.Series,
                       levels=INTERVAL) -> tuple[float, float]:
    """Quantiles of out-of-fold residuals r_i = y_i - y_hat_i(-k) on the log scale."""
    cv = KFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    oof = cross_val_predict(clone(bundle["model"]), X_train, y_train, cv=cv)
    q_low, q_high = np.quantile(np.asarray(y_train) - oof, levels)
    return float(q_low), float(q_high)


def make_input(answers: dict, features: list[str]) -> pd.DataFrame:
    """One-row feature table in the column order the model was trained on."""
    missing = [f for f in features if f not in answers]
    if missing:
        raise ValueError(f"missing characteristics: {missing}")
    return pd.DataFrame([{f: answers[f] for f in features}])


def predict_home(bundle: dict, meta: dict, X: pd.DataFrame, explainer=None) -> dict:
    """Point prediction, 80% interval and percentage effects for one home."""
    y_hat = float(bundle["model"].predict(X)[0])
    phi, base = shap_values(bundle, X, explainer)
    effects = pd.DataFrame({
        "feature": phi.columns,
        "label": [describe(f, X.iloc[0][f]) for f in phi.columns],
        "phi": phi.iloc[0].to_numpy(),
    })
    effects["effect_%"] = 100 * (np.exp(effects["phi"]) - 1)
    effects = effects.reindex(effects["phi"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return {
        "prediction": float(back_transform(y_hat, bundle["smearing"])),
        "low": float(np.exp(y_hat + meta["q_low"])),
        "high": float(np.exp(y_hat + meta["q_high"])),
        "average_home": float(back_transform(base, bundle["smearing"])),
        "log_prediction": y_hat,
        "phi_0": base,
        "effects": effects,
    }


def coverage(E, y_hat_log, q_low: float, q_high: float) -> float:
    """Share of homes whose actual consumption lies inside the interval."""
    E = np.asarray(E)
    return float(np.mean((E >= np.exp(y_hat_log + q_low)) & (E <= np.exp(y_hat_log + q_high))))


def run(target: str) -> dict:
    X_tr, X_te, y_tr, y_te, E_tr, E_te = test_split(target)
    bundle = load_bundle(target)
    q_low, q_high = residual_quantiles(bundle, X_tr, y_tr)
    pred_te = bundle["model"].predict(X_te)

    rows = [{"target": target, "group": "All homes", "n": len(X_te), "coverage": coverage(E_te, pred_te, q_low, q_high)}]
    for g, idx in X_te.groupby("PROP_TYPE").groups.items():
        rows.append({"target": target, "group": g, "n": len(idx),
                     "coverage": coverage(E_te.loc[idx], bundle["model"].predict(X_te.loc[idx]), q_low, q_high)})
    cov = pd.DataFrame(rows)

    comparison = pd.read_csv(config.FIGURES_DIR / f"table06_model_comparison_{target}.csv", index_col=0)
    groups = pd.read_csv(config.FIGURES_DIR / f"table07_group_prop_type_{target}.csv")
    meta = {
        "model": bundle["name"], "features": bundle["features"], "smearing": bundle["smearing"],
        "q_low": q_low, "q_high": q_high, "interval": list(INTERVAL),
        "test_coverage": rows[0]["coverage"],
        "test_MAE": float(comparison.loc[bundle["name"], "MAE"]),
        "test_R2": float(comparison.loc[bundle["name"], "R2"]),
        "n_train": len(X_tr), "n_test": len(X_te),
        "mae_pct_by_prop_type": dict(zip(groups["group"], groups["MAE_%_of_mean"].round(1))),
        "categories": {c: sorted(pd.concat([X_tr, X_te])[c].unique().tolist()) for c in ["PROP_TYPE", "REGION"]},
    }
    print(f"[{target}] 80% interval: x{np.exp(q_low):.2f} to x{np.exp(q_high):.2f} of the median prediction; "
          f"test coverage {100 * meta['test_coverage']:.1f}%")
    return {"meta": meta, "coverage": cov}


def main() -> None:
    results = {t: run(t) for t in config.TARGETS}
    with open(METADATA, "w") as f:
        json.dump({t: r["meta"] for t, r in results.items()}, f, indent=2)
    pd.concat([r["coverage"] for r in results.values()]).round(4).to_csv(
        config.FIGURES_DIR / "table14_interval_coverage.csv", index=False)
    print(f"saved {METADATA.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
