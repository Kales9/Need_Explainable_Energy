"""Statistical tests for the hypotheses.

Implements Section 7 of docs/mathematical_framework.md:
  * H1: paired repeated cross-validation, Wilcoxon signed-rank test and the
        corrected resampled t-test (Nadeau & Bengio, 2003)
  * H3: Spearman rank correlation between two importance rankings
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import RepeatedKFold

from src import config
from src.evaluate import back_transform, smearing_factor
from sklearn.metrics import mean_absolute_error


def paired_cv_mae(pipe_a, pipe_b, X, y, E) -> pd.DataFrame:
    """MAE (kWh) of two models on identical folds of repeated K-fold CV.

    Returns one row per fold: MAE_a, MAE_b and d = MAE_a - MAE_b.
    """
    rkf = RepeatedKFold(n_splits=config.CV_FOLDS, n_repeats=config.CV_REPEATS,
                        random_state=config.RANDOM_STATE)
    rows = []
    for k, (tr, te) in enumerate(rkf.split(X)):
        maes = []
        for pipe in (pipe_a, pipe_b):
            model = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
            s = smearing_factor(y.iloc[tr], model.predict(X.iloc[tr]))
            E_hat = back_transform(model.predict(X.iloc[te]), s)
            maes.append(mean_absolute_error(E.iloc[te], E_hat))
        rows.append({"fold": k + 1, "MAE_a": maes[0], "MAE_b": maes[1], "d": maes[0] - maes[1],
                     "n_train": len(tr), "n_test": len(te)})
    return pd.DataFrame(rows)


def wilcoxon_h1(d) -> dict:
    """One-sided Wilcoxon signed-rank test. H1: median(d) > 0."""
    res = stats.wilcoxon(d, alternative="greater")
    return {"W_plus": float(res.statistic), "p_value": float(res.pvalue)}


def corrected_t_h1(d, n_train: int, n_test: int) -> dict:
    """Corrected resampled t-test (Nadeau & Bengio, 2003), one-sided.

    t = mean(d) / sqrt((1/J + n_test/n_train) * var(d))
    """
    d = np.asarray(d)
    J = len(d)
    var = d.var(ddof=1)
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    p = 1 - stats.t.cdf(t, df=J - 1)
    return {"t": float(t), "p_value": float(p), "df": J - 1}


def spearman_h3(rank_a: pd.Series, rank_b: pd.Series) -> dict:
    """Spearman rho between two importance scores indexed by feature."""
    common = rank_a.index.intersection(rank_b.index)
    rho, p = stats.spearmanr(rank_a[common], rank_b[common])
    return {"rho": float(rho), "p_value": float(p), "n_features": len(common)}
