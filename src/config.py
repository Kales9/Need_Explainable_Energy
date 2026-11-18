"""Project configuration: paths, feature definitions and experiment settings.

Every other module imports its settings from here so that the analysis is
reproducible and changes are made in one place. Feature definitions follow the
NEED Anonymised Dataset 2025 metadata (DESNZ, 2025).
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw" / "anon2025_50k.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

# ---------------------------------------------------------------- targets
YEAR = 2023
TARGETS = {
    # name: (consumption column, validation-flag column)
    "gas": (f"Gcons{YEAR}", f"GasValFlag{YEAR}"),          # primary target (weather-corrected)
    "electricity": (f"Econs{YEAR}", f"ElecValFlag{YEAR}"),  # secondary target
}
VALID_FLAG = "V"  # keep only consumption based on real meter readings

# ---------------------------------------------------------------- features
# Ordered bands -> integer scores that preserve order (Mathematical Framework, Section 4)
ORDINAL_FEATURES = {
    "PROP_AGE_BAND": [1, 2, 3, 4],                       # 1 = pre-1930 ... 4 = 2000+
    "FLOOR_AREA_BAND": [1, 2, 3, 4, 5],                  # 1 = <=50 m2 ... 5 = >200 m2
    "COUNCIL_TAX_BAND": list("ABCDEFGHI"),
    "EPC_SCORE": ["F/G", "E", "D", "C", "A/B"],          # higher = more efficient
    "IMD_BAND": [1, 2, 3, 4, 5],                         # 1 = most deprived (merged Eng/Wales)
}
NOMINAL_FEATURES = ["PROP_TYPE", "REGION", "CONSERVATORY"]  # one-hot encoded
BINARY_FEATURES = ["LI_FLAG", "CWI_FLAG", "PV_FLAG", "NO_EPC", "MAIN_HEAT_FUEL_GAS"]

# ---------------------------------------------------------------- experiment
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
CV_REPEATS = 5            # 5 x 5 = 25 paired scores for H1
N_SEARCH_ITER = 30        # randomised hyperparameter search iterations
PERM_REPEATS = 10         # permutation importance repeats (R)
BOOTSTRAP_ITER = 1000     # bootstrap resamples for H2 confidence intervals
ALPHA = 0.05              # significance level for H1
RHO_THRESHOLD = 0.7       # agreement threshold for H3
