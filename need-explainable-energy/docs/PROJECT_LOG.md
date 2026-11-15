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
| 12/11/2026 | Repository created and shared with supervisor and Project Coordinator | Required by the CW2 brief |
