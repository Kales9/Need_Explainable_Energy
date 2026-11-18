"""Train, tune and evaluate all models for both targets.

Pipeline (Framework, Sections 3-7):
  1. 80/20 train-test split
  2. hyperparameter tuning by randomised search with 5-fold CV (training set)
  3. selection of the best model by cross-validated MAE (training set)
  4. test-set evaluation in kWh, with and without the smearing correction
  5. MAE by region and property type (RQ4)
  6. H1: repeated 5x5 CV, Wilcoxon and corrected resampled t-test
  7. sensitivity analysis excluding Tukey outliers

Outputs are written to reports/figures/ (tables) and models/ (trained models).

Usage (from the repository root):
    python -m src.train                 # both targets
    python -m src.train --target gas    # one target
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, cross_val_score, train_test_split

from src import config
from src.data_prep import outlier_mask
from src.evaluate import back_transform, group_metrics, metrics, smearing_factor
from src.features import split_xy
from src.models import MODEL_NAMES, tune
from src.stats_tests import corrected_t_h1, paired_cv_mae, wilcoxon_h1

N_ITER = {"Random Forest": 15, "XGBoost": config.N_SEARCH_ITER, "LightGBM": config.N_SEARCH_ITER}


def cv_mae_log(pipe, X, y) -> float:
    """Mean 5-fold CV MAE on the log scale (the tuning criterion)."""
    cv = KFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    return float(-cross_val_score(clone(pipe), X, y, cv=cv, scoring="neg_mean_absolute_error").mean())


def evaluate_on_test(model, X_tr, y_tr, X_te, E_te) -> tuple[dict, float, np.ndarray]:
    s = smearing_factor(y_tr, model.predict(X_tr))
    pred_log = model.predict(X_te)
    with_s = metrics(E_te, back_transform(pred_log, s))
    without_s = metrics(E_te, back_transform(pred_log, 1.0))
    row = {f"{k}": v for k, v in with_s.items()}
    row.update({f"{k}_no_smearing": v for k, v in without_s.items()})
    row["smearing_S"] = s
    return row, s, back_transform(pred_log, s)


def run(target: str) -> None:
    start = time.time()
    out = config.FIGURES_DIR
    out.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    table = pd.read_csv(config.PROCESSED_DIR / f"{target}_{config.YEAR}.csv")
    X, y, E = split_xy(table)
    X_tr, X_te, y_tr, y_te, E_tr, E_te = train_test_split(
        X, y, E, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE)
    print(f"[{target}] train {len(X_tr):,}  test {len(X_te):,}")

    # 1-4. tune, select, evaluate
    fitted, params, rows, preds = {}, {}, [], {}
    for name in MODEL_NAMES:
        t0 = time.time()
        model, best = tune(name, X_tr, y_tr, n_iter=N_ITER.get(name, 0))
        fitted[name], params[name] = model, best
        row, s, E_hat = evaluate_on_test(model, X_tr, y_tr, X_te, E_te)
        row.update({"model": name, "cv_MAE_log": cv_mae_log(model, X_tr, y_tr),
                    "train_seconds": round(time.time() - t0, 1)})
        rows.append(row)
        preds[name] = E_hat
        joblib.dump({"model": model, "smearing": s, "features": list(X.columns), "target": target},
                    config.MODELS_DIR / f"{target}_{name.replace(' ', '_').lower()}.pkl")
        print(f"  {name:18s} test MAE {row['MAE']:8.0f} kWh  R2 {row['R2']:.3f}  ({row['train_seconds']}s)")

    comparison = pd.DataFrame(rows).set_index("model")
    comparison = comparison[["cv_MAE_log", "MAE", "RMSE", "R2", "MAE_no_smearing", "RMSE_no_smearing",
                             "R2_no_smearing", "smearing_S", "train_seconds"]]
    best_name = comparison.drop(index="Linear Regression")["cv_MAE_log"].idxmin()
    comparison["selected"] = comparison.index == best_name
    comparison.round(4).to_csv(out / f"table06_model_comparison_{target}.csv")
    with open(out / f"tuned_params_{target}.json", "w") as f:
        json.dump({k: {p: (v if isinstance(v, (int, float, str, type(None))) else float(v))
                       for p, v in d.items()} for k, d in params.items()}, f, indent=2)
    print(f"  best ensemble by CV: {best_name}")

    # test-set predictions for plots
    pd.DataFrame({"E": E_te.values, **{n: p for n, p in preds.items()},
                  "REGION": X_te["REGION"].values, "PROP_TYPE": X_te["PROP_TYPE"].values}
                 ).to_csv(config.PROCESSED_DIR / f"test_predictions_{target}.csv", index=False)

    # 5. generalisation across groups (RQ4)
    for col in ["REGION", "PROP_TYPE"]:
        g = group_metrics(E_te, preds[best_name], X_te[col])
        g.round(2).to_csv(out / f"table07_group_{col.lower()}_{target}.csv", index=False)

    # 6. H1: Linear Regression (a) vs best ensemble (b) on identical folds
    folds = paired_cv_mae(fitted["Linear Regression"], fitted[best_name], X_tr, y_tr, E_tr)
    folds.to_csv(out / f"h1_folds_{target}.csv", index=False)
    w = wilcoxon_h1(folds["d"])
    t = corrected_t_h1(folds["d"], int(folds["n_train"].iloc[0]), int(folds["n_test"].iloc[0]))
    h1 = pd.DataFrame([{
        "comparison": f"Linear Regression vs {best_name}", "folds": len(folds),
        "mean_MAE_LR": folds["MAE_a"].mean(), "mean_MAE_ensemble": folds["MAE_b"].mean(),
        "mean_d": folds["d"].mean(), "median_d": folds["d"].median(),
        "folds_ensemble_better": int((folds["d"] > 0).sum()),
        "wilcoxon_W_plus": w["W_plus"], "wilcoxon_p": w["p_value"],
        "corrected_t": t["t"], "corrected_t_p": t["p_value"],
        "H1_supported": (w["p_value"] < config.ALPHA) and (t["p_value"] < config.ALPHA),
    }])
    h1.round(6).to_csv(out / f"table08_h1_{target}.csv", index=False)
    print(f"  H1: mean d = {h1['mean_d'][0]:.1f} kWh, Wilcoxon p = {w['p_value']:.4g}, "
          f"corrected t p = {t['p_value']:.4g}, supported = {bool(h1['H1_supported'][0])}")

    # 7. sensitivity: retrain without Tukey outliers (k = 1.5)
    keep_tr = ~outlier_mask(E_tr).values
    keep_te = ~outlier_mask(E_te).values
    sens = []
    for name in ["Linear Regression", best_name]:
        m = clone(fitted[name]).fit(X_tr[keep_tr], y_tr[keep_tr])
        s = smearing_factor(y_tr[keep_tr], m.predict(X_tr[keep_tr]))
        for label, mask in [("full test set", np.ones(len(X_te), bool)), ("test set without outliers", keep_te)]:
            r = metrics(E_te[mask], back_transform(m.predict(X_te[mask]), s))
            sens.append({"model": name, "trained_on": "without outliers", "evaluated_on": label,
                         "n_test": int(mask.sum()), **r})
        r = metrics(E_te[keep_te], preds[name][keep_te])
        sens.append({"model": name, "trained_on": "all valid records", "evaluated_on": "test set without outliers",
                     "n_test": int(keep_te.sum()), **r})
    pd.DataFrame(sens).round(4).to_csv(out / f"table09_sensitivity_{target}.csv", index=False)
    print(f"[{target}] finished in {(time.time() - start) / 60:.1f} min")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=list(config.TARGETS), default=None)
    args = parser.parse_args()
    for target in ([args.target] if args.target else list(config.TARGETS)):
        run(target)


if __name__ == "__main__":
    main()
