# Project Log

A dated record of activities, decisions and the reasons for them. It is used as evidence for the Project Management and Methodology sections of the report.

| Date | Activity / decision | Reason / outcome |
|---|---|---|
| 10/10/2026 | Selected NEED Anonymised Dataset 2025 (50k sample) | Official UK Government data, open licence, property-level consumption; avoids Kaggle/UCI datasets |
| 10/10/2026 | Restricted scope to England and Wales | NEED does not cover Scotland or Northern Ireland |
| 10/10/2026 | Gas = primary target, electricity = secondary | Gas demand is more strongly linked to building characteristics; electricity is driven more by occupant behaviour, which NEED does not record |
| 10/10/2026 | Ethics application submitted (P197017) | Required before any data analysis |
| 12/10/2026 | CW1 project proposal submitted | Milestone M1 |
| ___/___/2026 | Ethics application approved | Milestone M2; data analysis may begin |
| ___/___/2026 | CW1 proposal passed (first attempt) | — |
| 12/11/2026 | Mathematical framework written (`docs/mathematical_framework.md`) | Supervisor requested the equations and how each is used |
| 12/11/2026 | Records filtered to validation flag `V` only | Excludes estimated (E), missing (O) and DESNZ-removed values (L, G) |
| 12/11/2026 | `CONSERVATORY_FLAG` treated as yes / no / unknown | 81.5% of values are blank, which the metadata defines as "unknown"; dropping these rows would lose most of the data |
| 12/11/2026 | IMD England and Wales bands merged into one deprivation band; region kept alongside | Two separate national indices; region controls for their differences |
| 12/11/2026 | Insulation flags interpreted as "installed under a government scheme since 2000" | Metadata definition; 0 does not mean uninsulated |
| 12/11/2026 | Added corrected resampled t-test alongside Wilcoxon for H1 | Repeated-CV folds are not independent (Nadeau & Bengio, 2003) |
| 15/11/2026 | Repository created on GitHub and shared with supervisor and Project Coordinator | Required by the CW2 brief |
| 15/11/2026 | Data preparation implemented and tested (6 tests pass) | Objective O2 complete |
| 15/11/2026 | "No EPC" given median score (D) plus a NO_EPC indicator | Keeps 12,904 gas records usable by the linear model (missing-indicator method) |
| 15/11/2026 | EDA: log transform reduces gas skew 1.46 → −0.58, electricity 2.72 → 0.20 | Confirms log target; mild over-correction for gas noted as a limitation |
| 15/11/2026 | EDA: floor area strongest association with gas (ρ = 0.44) | Supports H2 a priori |
| 15/11/2026 | EDA: insulation flags show almost no raw difference in consumption | Likely confounded by scheme targeting; no causal claims |
| 15/11/2026 | EDA: council tax correlated with floor area (ρ = 0.56) and deprivation (ρ = 0.59) | Expected to affect agreement between SHAP and permutation importance (H3) |
| 15/11/2026 | Groups with fewer than 30 homes excluded from summary comparisons | Council tax band I has only 3 homes |
| 15/11/2026 | Data-quality audit against DESNZ metadata (`src/data_quality.py`) | All structural, category, range, rounding and flag-consistency checks passed |
| 15/11/2026 | 6 exact duplicate rows found; kept | None has a valid 2023 reading, so none enters either modelling table; no property ID exists to confirm true duplication |
| 15/11/2026 | Outlier treatment made explicit (Tukey's rule on log scale): 2.77% gas, 0.75% electricity flagged at k = 1.5; none at k = 3 | Required by approved ethics methodology; outliers are valid readings so they are kept, with a sensitivity analysis excluding them |
| 15/11/2026 | Checked implementation against approved ethics application wording | All approved methods covered; additional analyses (repeated CV, statistical tests, smearing) use the same anonymised data and stay within the approved scope |
