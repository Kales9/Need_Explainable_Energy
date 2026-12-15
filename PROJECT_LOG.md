# Project Log

A dated record of activities, decisions and the reasons for them. It is used as evidence for the Project Management and Methodology sections of the report.

| Date | Activity / decision | Reason / outcome |
|---|---|---|
| 10/10/2026 | Selected NEED Anonymised Dataset 2025 (50k sample) | Official UK Government data, open licence, property-level consumption; avoids Kaggle/UCI datasets |
| 10/10/2026 | Restricted scope to England and Wales | NEED does not cover Scotland or Northern Ireland |
| 10/10/2026 | Gas = primary target, electricity = secondary | Gas demand is more strongly linked to building characteristics; electricity is driven more by occupant behaviour, which NEED does not record |
| 10/10/2026 | Ethics application submitted (P197017) | Required before any data analysis |
| 12/10/2026 | CW1 project proposal submitted | Milestone M1 |
| 
| 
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
| 18/11/2026 | Repository restructured so project files sit at the repository root; working copy moved outside OneDrive | Clearer for assessors; avoids file-sync conflicts |
| 18/11/2026 | Hyperparameter search: 30 settings for XGBoost/LightGBM, 15 for Random Forest | Random Forest is several times slower to fit; keeps total run time practical |
| 18/11/2026 | Best ensemble selected by cross-validated MAE on training data, not by test score | Prevents optimistic bias; test set used once |
| 18/11/2026 | Results: gas R² ≈ 0.36, MAE ≈ 4,000 kWh; electricity R² ≈ 0.13, MAE ≈ 1,600 kWh | Objectives O4 and O5 met |
| 18/11/2026 | H1 supported for both targets (25/25 folds, p < 0.001) but improvement is small (26 kWh gas, 45 kWh electricity) | Statistical vs practical significance to be discussed |
| 18/11/2026 | Smearing increases electricity MAE but improves RMSE and R² | Both versions reported; median vs mean prediction discussed |
| 18/11/2026 | Flats predicted least accurately (gas MAE 47% of mean vs 29% for detached) | Fairness consideration for the ethics section |
| 18/11/2026 | Sensitivity analysis: excluding outliers changes MAE by < 1% | Conclusions robust to outlier treatment |
| 18/11/2026 | SHAP computed with TreeSHAP on the full test set and summed over dummy columns per characteristic | One importance value per original characteristic; additivity verified (max error ~1e-14) |
| 18/11/2026 | Permutation importance shuffles each raw characteristic (all its dummy columns together), 10 repeats, MAE in kWh | Consistent grouping with SHAP; error measured in real units |
| 18/11/2026 | H2 supported: floor area ranked first in 100% of 1,000 bootstrap samples (gas) | Objective O6; RQ3 answered |
| 18/11/2026 | H3 supported: Spearman rho = 0.94 (gas), 0.85 (electricity) | Explanations are consistent across methods |
| 18/11/2026 | Scheme insulation associated with lower gas use only after adjusting for other characteristics | Confirms confounding seen in EDA; reported as association, not causal effect |
| 18/11/2026 | Coded values shown with readable labels in figures | Clearer for report readers and app users |
| 18/11/2026 | Streamlit app built with Estimate, Insights and About pages | Artefact delivers real-time predictions with explanations as approved in the ethics application |
| 18/11/2026 | 80% prediction range from out-of-fold training residuals; test coverage 79.9% (gas), 80.1% (electricity) | Communicates uncertainty to users; interval calibrated without using the test set |
| 18/11/2026 | Range coverage lower for flats (69% gas, 75% electricity); app warns when a property type is predicted less reliably | Fairness: users of flats are told estimates are less certain |
| 18/11/2026 | Gas estimate not shown for homes without mains gas heating | Gas model trained only on gas-heated homes; avoids extrapolation |
| 18/11/2026 | Selected models committed to the repository | App runs without retraining |
| 18/11/2026 | App redesigned: custom theme, estimate cards with range scale, characteristic effects as diverging bars, interactive effects by category on the Insights page | Clearer for non-technical users; consistent colours for gas, electricity, raising and lowering effects |
| 21/11/2026 | Heuristic (Nielsen) and accessibility (WCAG 2.2 contrast) evaluation of the application | "Lowers" colour failed AA contrast (4.2:1); darkened to #17735A (5.8:1); all text now meets AA |
| 21/11/2026 | Test coverage measured with pytest-cov: 65% of statements overall; 100% of features/evaluation code, 97% of the app | Uncovered code is mainly end-to-end scripts (train.py, data_quality.py), verified by full pipeline runs |
| 27/11/2026 | App interface redesigned with a dark black-and-grey theme and separate pages: Welcome (greeting and "Get started"), Describe the home, Your estimate, Insights and About; hover feedback on cards, rows and buttons; plain-language "In short" summary of each estimate | More engaging and easier for non-technical users; model, results and tests unchanged |
| 27/11/2026 | Answers kept when returning from the estimate to the form; app test updated for the new page flow | No need to re-enter details; 24 tests pass |
| 27/11/2026 | WCAG 2.2 contrast re-checked for the dark theme: all text pairs at least 4.5:1; waving animation and hover movement switched off for users who prefer reduced motion | All text meets AA |
| 27/11/2026 | Separate full-screen Welcome page (animated greeting, feature cards, Get started) as the entry point; main application with a glass header of decorative badges and section tabs for Estimate, Insights and About | Clear entry point; header is visual only, navigation stays in one place inside the app |
| 27/11/2026 | Consistent design system in style.css: shared tokens, glass surfaces, staggered entrance, hover lift, animated gradients; layouts for mobile, tablet and desktop; all motion off under reduced-motion settings | Polished, responsive interface; text contrast at least 4.5:1 |
| 27/11/2026 | Welcome page given a custom animated illustration (house with glowing windows, flickering flame, orbiting energy dot) and matching line icons; gradient edge on card hover; accent marks on section headings | Distinctive, consistent visual identity without third-party images |
## Weekly Progress by Module Week

- **Weeks 1–4:** Literature review (O1), research questions and ethics application drafted; ethics approval granted on 16 October 2026 (Week 4).
- **Weeks 5–6:** Method design and study of gradient boosting, SHAP, permutation importance and Streamlit.
- **Week 7:** Software environment and repository set up.
- **Week 8:** Data quality audit, data preparation and exploratory analysis (O2 and O3, and the mathematical framework).
- **Week 9:** Modelling evaluation and expectations (O4 to O6), and the first version of the application (O7).
- **Week 10:** Application redesign, testing and evaluation, and the start of report writing.
- **Week 11:** Report completed.
- **Week 12:** Final checks of the report and repository.
- **Week 13:** Submission.