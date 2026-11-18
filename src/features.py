"""Target transformation and feature encoding.

Implements Sections 3 and 4 of docs/mathematical_framework.md:
  * y = ln(E)                        (make_target)
  * one-hot encoding of nominal features, ordinal/binary passed through
                                     (build_preprocessor)
  * mapping of encoded columns back to the original characteristics so that
    SHAP values can be summed per characteristic (feature_groups)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

NOMINAL = ["PROP_TYPE", "REGION", "CONSERVATORY"]


def make_target(consumption_kwh: pd.Series) -> pd.Series:
    """y_i = ln(E_i)  (Framework, Section 3)."""
    return np.log(consumption_kwh)


def split_xy(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return features X, log target y and raw consumption E."""
    E = table["consumption_kwh"]
    X = table.drop(columns="consumption_kwh")
    return X, make_target(E), E


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """One-hot encode nominal features (K-1 dummies); pass ordinal and binary through."""
    nominal = [c for c in NOMINAL if c in X.columns]
    other = [c for c in X.columns if c not in nominal]
    return ColumnTransformer(
        [
            ("nominal", OneHotEncoder(drop="first", handle_unknown="ignore",
                                      sparse_output=False), nominal),
            ("numeric", "passthrough", other),
        ],
        verbose_feature_names_out=False,
    )


def feature_groups(encoded_names, original_columns) -> dict[str, str]:
    """Map each encoded column to the original characteristic it came from.

    e.g. 'PROP_TYPE_Flat' -> 'PROP_TYPE'. Used to sum SHAP values per
    characteristic (Framework, Section 4 and 8).
    """
    groups = {}
    for name in encoded_names:
        match = [c for c in original_columns if name == c or name.startswith(c + "_")]
        groups[name] = max(match, key=len) if match else name
    return groups
