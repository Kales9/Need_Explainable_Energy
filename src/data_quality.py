"""Data-quality audit of the raw NEED file against the published DESNZ metadata.

Checks structure, permitted categories, value ranges, rounding, flag consistency
and duplicates, and writes the results to reports/figures/table00_data_quality.csv.

Usage (from the repository root):
    python -m src.data_quality
"""
from __future__ import annotations

import pandas as pd

from src import config
from src.data_prep import load_raw

YEARS = range(2005, 2024)
PERMITTED = {
    "PROP_TYPE": {"Detached", "Semi detached", "Mid terrace", "End terrace", "Bungalow", "Flat"},
    "PROP_AGE_BAND": {1, 2, 3, 4},
    "FLOOR_AREA_BAND": {1, 2, 3, 4, 5},
    "COUNCIL_TAX_BAND": set("ABCDEFGHI"),
    "EPC": {"A/B", "C", "D", "E", "F/G", "No EPC"},
    "CONSERVATORY_FLAG": {0, 1},
    "IMD_BAND_ENG": {1, 2, 3, 4, 5},
    "IMD_BAND_WALES": {1, 2, 3, 4, 5},
    "LI_FLAG": {0, 1}, "CWI_FLAG": {0, 1}, "PV_FLAG": {0, 1},
    "MAIN_HEAT_FUEL": {1, 2},
}
LIMITS = {"Gcons": ("GasValFlag", 1_000, 50_000), "Econs": ("ElecValFlag", 500, 25_000)}


def audit(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def check(name, issues, note=""):
        rows.append({"check": name, "issues": int(issues), "result": "pass" if issues == 0 else "review", "note": note})

    expected_cols = list(PERMITTED) + ["REGION", "LI_DATE", "CWI_DATE", "PV_DATE"] + [
        f"{p}{y}" for p in ("Gcons", "GasValFlag", "Econs", "ElecValFlag") for y in YEARS]
    check("Rows = 50,000", abs(len(df) - 50_000))
    check("Columns match metadata", len(set(expected_cols) ^ set(df.columns)))

    for col, allowed in PERMITTED.items():
        check(f"{col}: only permitted values", (~df[col].dropna().isin(allowed)).sum())

    wales = df["REGION"] == "W92000004"
    check("IMD: each home has exactly one national band",
          (df["IMD_BAND_ENG"].isna() == df["IMD_BAND_WALES"].isna()).sum())
    check("IMD: Welsh homes use the Wales index", df.loc[wales, "IMD_BAND_WALES"].isna().sum())

    for prefix, (flag, lo, hi) in LIMITS.items():
        out_of_range = blank_valid = not_rounded = value_when_removed = 0
        for y in YEARS:
            v, f = df[f"{prefix}{y}"], df[f"{flag}{y}"]
            out_of_range += ((f == "V") & ~v.between(lo, hi)).sum()
            blank_valid += ((f == "V") & v.isna()).sum()
            not_rounded += (v.notna() & (v % 100 != 0)).sum()
            value_when_removed += (f.isin(["L", "G", "O"]) & v.notna()).sum()
        check(f"{prefix}: valid values within {lo:,}-{hi:,} kWh", out_of_range)
        check(f"{prefix}: valid flag always has a value", blank_valid)
        check(f"{prefix}: values rounded to 100 kWh", not_rounded)
        check(f"{prefix}: removed flags (L/G/O) have no value", value_when_removed)

    for measure, (flag, date, first) in {"LI": ("LI_FLAG", "LI_DATE", 2000),
                                         "CWI": ("CWI_FLAG", "CWI_DATE", 2000),
                                         "PV": ("PV_FLAG", "PV_DATE", 2010)}.items():
        mismatch = ((df[flag] == 1) & df[date].isna()).sum() + ((df[flag] == 0) & df[date].notna()).sum()
        check(f"{measure}: flag and installation year agree", mismatch)
        check(f"{measure}: installation year >= {first}", (df[date].dropna() < first).sum())

    valid_gas = df[f"GasValFlag{config.YEAR}"] == "V"
    check("Valid 2023 gas homes are gas-heated", (df.loc[valid_gas, "MAIN_HEAT_FUEL"] != 1).sum())

    dup = df[df.duplicated(keep=False)]
    used = dup[(dup[f"GasValFlag{config.YEAR}"] == "V") | (dup[f"ElecValFlag{config.YEAR}"] == "V")]
    check("Exact duplicate rows", df.duplicated().sum(),
          f"{len(used)} of the duplicated rows have valid 2023 readings, so none enter the modelling tables")
    check("Duplicate rows entering modelling tables", len(used))
    return pd.DataFrame(rows)


def main() -> None:
    report = audit(load_raw())
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(config.FIGURES_DIR / "table00_data_quality.csv", index=False)
    print(report.to_string(index=False))
    print(f"\n{(report['result'] == 'pass').sum()} of {len(report)} checks passed.")


if __name__ == "__main__":
    main()
