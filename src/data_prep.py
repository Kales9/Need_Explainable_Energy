"""Data preparation for the NEED Anonymised Dataset 2025.

Implements Sections 2 and 4 of docs/mathematical_framework.md:
  * keep only records with a valid (V) 2023 consumption flag,
  * merge the England and Wales deprivation bands,
  * encode ordered bands as integer scores,
  * treat blank conservatory values as "unknown" (metadata definition),
  * add a missing-indicator for properties without an EPC,
  * identify outliers on the log scale (Tukey's rule) for sensitivity analysis.

Usage (from the repository root):
    python -m src.data_prep
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

# Ordered-band mappings (higher score = later band / more efficient / less deprived)
AGE_MAP = {1: 1, 2: 2, 3: 3, 4: 4}
FLOOR_MAP = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
COUNCIL_TAX_MAP = {band: i + 1 for i, band in enumerate("ABCDEFGHI")}
EPC_MAP = {"F/G": 1, "E": 2, "D": 3, "C": 4, "A/B": 5}

REGION_NAMES = {
    "E12000001": "North East", "E12000002": "North West",
    "E12000003": "Yorkshire and The Humber", "E12000004": "East Midlands",
    "E12000005": "West Midlands", "E12000006": "East of England",
    "E12000007": "London", "E12000008": "South East",
    "E12000009": "South West", "W92000004": "Wales",
}

FEATURES = [
    "PROP_TYPE", "PROP_AGE_BAND", "FLOOR_AREA_BAND", "COUNCIL_TAX_BAND",
    "EPC_SCORE", "NO_EPC", "IMD_BAND", "REGION", "CONSERVATORY",
    "LI_FLAG", "CWI_FLAG", "PV_FLAG", "MAIN_HEAT_FUEL_GAS",
]


def load_raw(path=config.RAW_DATA) -> pd.DataFrame:
    """Read the raw NEED 50k CSV."""
    return pd.read_csv(path, low_memory=False)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the model features described in Section 4 of the framework."""
    out = pd.DataFrame(index=df.index)
    out["PROP_TYPE"] = df["PROP_TYPE"].astype(str)
    out["PROP_AGE_BAND"] = df["PROP_AGE_BAND"].map(AGE_MAP)
    out["FLOOR_AREA_BAND"] = df["FLOOR_AREA_BAND"].map(FLOOR_MAP)
    out["COUNCIL_TAX_BAND"] = df["COUNCIL_TAX_BAND"].map(COUNCIL_TAX_MAP)

    # EPC: ordered score, with "No EPC" flagged separately and given the median
    # score (D = 3) so that linear models can use the column (missing-indicator method)
    out["NO_EPC"] = (df["EPC"] == "No EPC").astype(int)
    out["EPC_SCORE"] = df["EPC"].map(EPC_MAP).fillna(EPC_MAP["D"]).astype(int)

    # Deprivation: England and Wales use separate indices -> one band, region kept
    out["IMD_BAND"] = df["IMD_BAND_ENG"].fillna(df["IMD_BAND_WALES"]).astype(int)
    out["REGION"] = df["REGION"].map(REGION_NAMES)

    # Conservatory: blank = unknown (DESNZ metadata), kept as its own category
    out["CONSERVATORY"] = df["CONSERVATORY_FLAG"].map({1.0: "Yes", 0.0: "No"}).fillna("Unknown")

    out["LI_FLAG"] = df["LI_FLAG"].astype(int)
    out["CWI_FLAG"] = df["CWI_FLAG"].astype(int)
    out["PV_FLAG"] = df["PV_FLAG"].astype(int)
    out["MAIN_HEAT_FUEL_GAS"] = (df["MAIN_HEAT_FUEL"] == 1).astype(int)
    return out


def prepare(df: pd.DataFrame, target: str = "gas") -> tuple[pd.DataFrame, dict]:
    """Return the modelling table for one target and a record of how many rows were kept.

    Only records whose validation flag is "V" are kept (Framework, Section 2).
    """
    cons_col, flag_col = config.TARGETS[target]
    counts = {"raw": len(df)}
    flags = df[flag_col].fillna("blank (no meter matched)")
    counts.update({f"flag_{k}": int(v) for k, v in flags.value_counts().items()})

    valid = df[df[flag_col] == config.VALID_FLAG]
    valid = valid[valid[cons_col].notna() & (valid[cons_col] > 0)]
    counts["kept"] = len(valid)

    table = engineer_features(valid)
    if table["MAIN_HEAT_FUEL_GAS"].nunique() == 1:     # constant in the gas model
        table = table.drop(columns="MAIN_HEAT_FUEL_GAS")
    table["consumption_kwh"] = valid[cons_col].astype(float)
    assert table.drop(columns="consumption_kwh").notna().all().all(), "unexpected missing feature values"
    return table.reset_index(drop=True), counts


def outlier_mask(consumption_kwh: pd.Series, k: float = 1.5) -> pd.Series:
    """Tukey outliers on the log scale (Framework, Section 3).

    A home is flagged if ln(E) lies outside [Q1 - k*IQR, Q3 + k*IQR].
    Flagged homes are valid meter readings, so they are KEPT in the main
    analysis; models are re-evaluated without them as a sensitivity check.
    """
    y = np.log(consumption_kwh)
    q1, q3 = y.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (y < q1 - k * iqr) | (y > q3 + k * iqr)


def main() -> None:
    raw = load_raw()
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for target in config.TARGETS:
        table, counts = prepare(raw, target)
        path = config.PROCESSED_DIR / f"{target}_{config.YEAR}.csv"
        table.to_csv(path, index=False)
        print(f"{target}: kept {counts['kept']:,} of {counts['raw']:,} records -> {path.name}")
        print("   flags:", {k: v for k, v in counts.items() if k.startswith('flag_')})
        for k in (1.5, 3.0):
            n = int(outlier_mask(table["consumption_kwh"], k).sum())
            print(f"   Tukey outliers (k={k}) on log scale: {n:,} ({100 * n / len(table):.2f}%)")


if __name__ == "__main__":
    main()
