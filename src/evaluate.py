"""Back-transformation and evaluation metrics.

Implements Sections 3 and 6 of docs/mathematical_framework.md:
  * smearing factor S = mean(exp(y - y_hat)) estimated on training data (Duan, 1983)
  * E_hat = exp(y_hat) * S
  * MAE, RMSE and R^2 in kWh, overall and by group (RQ4)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def smearing_factor(y_true_log, y_pred_log) -> float:
    """S = (1/n) * sum exp(y_i - y_hat_i), computed on training data."""
    return float(np.mean(np.exp(np.asarray(y_true_log) - np.asarray(y_pred_log))))


def back_transform(y_pred_log, smearing: float = 1.0) -> np.ndarray:
    """E_hat = exp(y_hat) * S. With S = 1 this estimates the median."""
    return np.exp(np.asarray(y_pred_log)) * smearing


def metrics(E_true, E_pred) -> dict:
    """MAE, RMSE and R^2 in kWh."""
    return {
        "MAE": mean_absolute_error(E_true, E_pred),
        "RMSE": float(np.sqrt(mean_squared_error(E_true, E_pred))),
        "R2": r2_score(E_true, E_pred),
    }


def group_metrics(E_true, E_pred, groups: pd.Series) -> pd.DataFrame:
    """MAE_g, RMSE_g and n_g for each group g (Framework, Section 6, RQ4)."""
    df = pd.DataFrame({"E": np.asarray(E_true), "E_hat": np.asarray(E_pred),
                       "group": np.asarray(groups)})
    rows = []
    for g, part in df.groupby("group"):
        m = metrics(part["E"], part["E_hat"]) if len(part) > 1 else {"MAE": np.nan, "RMSE": np.nan, "R2": np.nan}
        rows.append({"group": g, "n": len(part), "MAE": m["MAE"], "RMSE": m["RMSE"],
                     "mean_kWh": part["E"].mean(), "MAE_%_of_mean": 100 * m["MAE"] / part["E"].mean()})
    return pd.DataFrame(rows).sort_values("MAE_%_of_mean").reset_index(drop=True)
