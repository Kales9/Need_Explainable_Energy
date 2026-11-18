"""Explainability: SHAP values, permutation importance and hypotheses H2-H3.

Implements Section 8 (and H2-H3 in Section 7) of docs/mathematical_framework.md:
  * TreeSHAP values phi_ij for the selected model, summed over the dummy
    columns of each original characteristic
  * global importance I_j = mean |phi_ij| with bootstrap confidence intervals (H2)
  * grouped permutation importance PI_j = MAE(shuffled j) - MAE in kWh
  * Spearman correlation between the SHAP and permutation rankings (H3)

Usage (from the repository root, after `python -m src.train`):
    python -m src.explain
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from src import config
from src.evaluate import back_transform
from src.features import feature_groups, split_xy
from src.stats_tests import spearman_h3

READABLE = {
    "FLOOR_AREA_BAND": "Floor area", "PROP_TYPE": "Property type", "PROP_AGE_BAND": "Property age",
    "EPC_SCORE": "EPC rating", "NO_EPC": "No EPC", "COUNCIL_TAX_BAND": "Council tax band",
    "IMD_BAND": "Deprivation band", "REGION": "Region", "CONSERVATORY": "Conservatory",
    "LI_FLAG": "Loft insulation (scheme)", "CWI_FLAG": "Cavity wall insulation (scheme)",
    "PV_FLAG": "Solar PV", "MAIN_HEAT_FUEL_GAS": "Gas heating",
}


# Human-readable values for coded characteristics (NEED metadata)
VALUE_LABELS = {
    "FLOOR_AREA_BAND": {1: "50 m² or less", 2: "51–100 m²", 3: "101–150 m²", 4: "151–200 m²", 5: "over 200 m²"},
    "PROP_AGE_BAND": {1: "before 1930", 2: "1930–1972", 3: "1973–1999", 4: "2000 or later"},
    "EPC_SCORE": {1: "F/G", 2: "E", 3: "D", 4: "C", 5: "A/B"},
    "COUNCIL_TAX_BAND": {i + 1: b for i, b in enumerate("ABCDEFGHI")},
    "IMD_BAND": {1: "1 (most deprived)", 2: "2", 3: "3", 4: "4", 5: "5 (least deprived)"},
    "NO_EPC": {0: "no", 1: "yes"},
    "LI_FLAG": {0: "no", 1: "yes"}, "CWI_FLAG": {0: "no", 1: "yes"}, "PV_FLAG": {0: "no", 1: "yes"},
    "MAIN_HEAT_FUEL_GAS": {0: "no", 1: "yes"},
}


def describe(feature: str, value) -> str:
    """'Property age: 2000 or later' style label for one characteristic."""
    shown = VALUE_LABELS.get(feature, {}).get(value, value)
    return f"{READABLE.get(feature, feature)}: {shown}"


def load_bundle(target: str, model_name: str | None = None) -> dict:
    """Load the selected model (or a named one) saved by src.train."""
    if model_name is None:
        comp = pd.read_csv(config.FIGURES_DIR / f"table06_model_comparison_{target}.csv", index_col=0)
        model_name = comp.index[comp["selected"]][0]
    path = config.MODELS_DIR / f"{target}_{model_name.replace(' ', '_').lower()}.pkl"
    bundle = joblib.load(path)
    bundle["name"] = model_name
    return bundle


def test_split(target: str):
    """Recreate the exact train/test split used in src.train."""
    table = pd.read_csv(config.PROCESSED_DIR / f"{target}_{config.YEAR}.csv")
    X, y, E = split_xy(table)
    return train_test_split(X, y, E, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE)


def shap_values(bundle: dict, X: pd.DataFrame, explainer=None) -> tuple[pd.DataFrame, float]:
    """TreeSHAP values on the log scale, summed per original characteristic.

    Returns (phi, phi_0) where phi has one column per original feature and
    phi_0 + phi.sum(axis=1) equals the model's log prediction (local accuracy).
    A TreeExplainer can be passed in to avoid rebuilding it for every call.
    """
    prep, model = bundle["model"].named_steps["prep"], bundle["model"].named_steps["model"]
    Z = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out(), index=X.index)
    explainer = explainer or shap.TreeExplainer(model)
    values = explainer.shap_values(Z)
    groups = feature_groups(Z.columns, X.columns)
    phi = pd.DataFrame(values, columns=Z.columns, index=X.index).T.groupby(groups).sum().T
    base = float(np.ravel(explainer.expected_value)[0])
    return phi[list(X.columns)], base


def global_importance(phi: pd.DataFrame, n_boot: int = config.BOOTSTRAP_ITER) -> pd.DataFrame:
    """I_j = mean |phi_ij|, with 95% bootstrap confidence intervals and rank stability."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    abs_phi = phi.abs().to_numpy()
    point = abs_phi.mean(axis=0)
    boots = np.empty((n_boot, abs_phi.shape[1]))
    top = np.zeros(abs_phi.shape[1])
    for b in range(n_boot):
        idx = rng.integers(0, len(abs_phi), len(abs_phi))
        boots[b] = abs_phi[idx].mean(axis=0)
        top[np.argmax(boots[b])] += 1
    out = pd.DataFrame({
        "feature": phi.columns, "mean_abs_shap": point,
        "ci_low": np.percentile(boots, 2.5, axis=0), "ci_high": np.percentile(boots, 97.5, axis=0),
        "share_of_boots_ranked_first": top / n_boot,
        "approx_effect_%": 100 * (np.exp(point) - 1),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    out.insert(1, "label", out["feature"].map(READABLE))
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def permutation_importance(bundle: dict, X: pd.DataFrame, E: pd.Series,
                           repeats: int = config.PERM_REPEATS) -> pd.DataFrame:
    """PI_j = mean over R shuffles of [MAE(X with column j shuffled) - MAE(X)], in kWh.

    Shuffling the raw column shuffles all of its one-hot columns together.
    """
    rng = np.random.default_rng(config.RANDOM_STATE)
    model, s = bundle["model"], bundle["smearing"]
    base = mean_absolute_error(E, back_transform(model.predict(X), s))
    rows = []
    for col in X.columns:
        increases = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[col] = rng.permutation(Xp[col].to_numpy())
            increases.append(mean_absolute_error(E, back_transform(model.predict(Xp), s)) - base)
        rows.append({"feature": col, "label": READABLE.get(col, col), "PI_kWh": np.mean(increases),
                     "PI_sd": np.std(increases, ddof=1), "PI_%_of_MAE": 100 * np.mean(increases) / base})
    return pd.DataFrame(rows).sort_values("PI_kWh", ascending=False).reset_index(drop=True)


def run(target: str) -> None:
    out = config.FIGURES_DIR
    X_tr, X_te, y_tr, y_te, E_tr, E_te = test_split(target)
    bundle = load_bundle(target)
    print(f"[{target}] explaining {bundle['name']} on {len(X_te):,} test homes")

    phi, base = shap_values(bundle, X_te)
    check = np.abs(base + phi.sum(axis=1).to_numpy() - bundle["model"].predict(X_te)).max()
    print(f"  SHAP local accuracy check: max |phi_0 + sum(phi) - f(x)| = {check:.2e}")
    phi.to_csv(config.PROCESSED_DIR / f"shap_values_{target}.csv", index=False)

    shap_imp = global_importance(phi)
    shap_imp.round(5).to_csv(out / f"table10_shap_importance_{target}.csv", index=False)

    perm = permutation_importance(bundle, X_te, E_te)
    perm.round(3).to_csv(out / f"table11_permutation_importance_{target}.csv", index=False)

    lin = permutation_importance(load_bundle(target, "Linear Regression"), X_te, E_te)
    lin.round(3).to_csv(out / f"table11b_permutation_importance_linear_{target}.csv", index=False)

    s_rank = shap_imp.set_index("feature")["mean_abs_shap"]
    p_rank = perm.set_index("feature")["PI_kWh"]
    l_rank = lin.set_index("feature")["PI_kWh"]
    h3 = spearman_h3(s_rank, p_rank)
    cross = spearman_h3(p_rank, l_rank)
    top = shap_imp.iloc[0]
    summary = pd.DataFrame([{
        "target": target, "model": bundle["name"],
        "H2_top_feature": top["feature"], "H2_top_share_of_bootstraps": top["share_of_boots_ranked_first"],
        "H2_supported": (target == "gas") and (top["feature"] == "FLOOR_AREA_BAND"),
        "H3_spearman_rho_SHAP_vs_PI": h3["rho"], "H3_p_value": h3["p_value"],
        "H3_supported": h3["rho"] >= config.RHO_THRESHOLD,
        "rho_PI_ensemble_vs_PI_linear": cross["rho"], "n_features": h3["n_features"],
        "shap_local_accuracy_max_error": check, "phi_0_log": base,
    }])
    summary.round(5).to_csv(out / f"table12_h2_h3_{target}.csv", index=False)
    print(f"  H2 top feature: {top['label']} (ranked first in {100 * top['share_of_boots_ranked_first']:.0f}% of bootstraps)")
    print(f"  H3 Spearman rho (SHAP vs permutation) = {h3['rho']:.3f}  supported = {h3['rho'] >= config.RHO_THRESHOLD}")


def main() -> None:
    for target in config.TARGETS:
        run(target)


if __name__ == "__main__":
    main()
