# Explainable Machine Learning for Household Energy Consumption Prediction (NEED)

**MSc Data Science and Computational Intelligence — 7005SCN Individual Research Project, Coventry University**
Author: Shrushti Kale (17084606) · Supervisor: Naqvi Syed · Ethics approval: P197017

## Project purpose

This project develops and evaluates machine learning models that predict annual household gas and electricity consumption in England and Wales from property and household characteristics in the UK Government's National Energy Efficiency Data-Framework (NEED). Explainable AI techniques (SHAP and permutation importance) identify and explain the factors that drive the predictions. The best model is deployed as a Streamlit web application that gives real-time predictions with explanations.

**Research questions**
- **RQ1:** How accurately can ML models predict household gas and electricity consumption?
- **RQ2:** Do tree-based ensembles outperform an interpretable linear baseline?
- **RQ3:** Which factors most influence predictions, and do SHAP and permutation importance agree?
- **RQ4:** How well do models generalise across regions and property types?

The mathematics behind every step, and where it is implemented, is in [`docs/mathematical_framework.md`](docs/mathematical_framework.md).

## Repository structure

```
need-explainable-energy/
├── app/                  Streamlit application (app.py) and its stylesheet (style.css)
├── .streamlit/           app theme
├── data/
│   ├── raw/              NEED files (downloaded by the user; not committed)
│   └── processed/        cleaned data produced by the pipeline (not committed)
├── docs/                 mathematical framework, project log, app screenshots
├── models/               selected models and app metadata
├── notebooks/            exploratory and reporting notebooks
├── reports/figures/      figures used in the report
├── src/                  reusable pipeline code
│   ├── config.py         paths, features and experiment settings
│   ├── data_quality.py   audit of raw data against DESNZ metadata
│   ├── data_prep.py      cleaning and feature engineering (Framework §2, §4)
│   ├── features.py       log target and encoding (Framework §3, §4)
│   ├── models.py         model pipelines and hyperparameter search (Framework §5)
│   ├── evaluate.py       smearing back-transform and metrics (Framework §3, §6)
│   ├── stats_tests.py    Wilcoxon, corrected t-test, Spearman (Framework §7)
│   ├── train.py          end-to-end training and evaluation
│   ├── explain.py        SHAP, permutation importance, H2 and H3 (Framework §7, §8)
│   └── predict.py        single-home prediction, 80% range and explanation (Framework §8.3)
├── tests/                automated tests
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10 or later
- Packages listed in `requirements.txt`

## Installation

```bash
git clone <repository-url>
cd need-explainable-energy
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

Then download the data as described in [`data/raw/README.md`](data/raw/README.md).

## Running the project

Run all commands from the repository root with the virtual environment activated.

| Step | Command | Output |
|---|---|---|
| 0. Data-quality audit | `python -m src.data_quality` | `reports/figures/table00_data_quality.csv` |
| 1. Prepare data | `python -m src.data_prep` | `data/processed/gas_2023.csv`, `electricity_2023.csv` |
| 2. Run tests | `pytest -q` | checks the data-preparation rules |
| 3. Exploratory analysis | open `notebooks/01_data_preparation_eda.ipynb` and *Run All* | figures and tables in `reports/figures/` |
| 4. Train and evaluate models | `python -m src.train` (about 15–40 min) | trained models in `models/`, result tables in `reports/figures/` |
| 5. Modelling results | open `notebooks/02_modelling_evaluation.ipynb` and *Run All* | model comparison, group errors, H1 test, sensitivity analysis |
| 6. Explanations | `python -m src.explain` (about 1–2 min) | SHAP and permutation importance tables, H2 and H3 results |
| 7. Explanation results | open `notebooks/03_explainability.ipynb` and *Run All* | global, category-level and household-level explanations |
| 8. Prepare the app | `python -m src.predict` (under 1 min) | `models/app_metadata.json`, prediction-range coverage table |
| 9. Launch the app | `streamlit run app/app.py` | opens the web application in the browser |

## The Streamlit application

**Welcome page:** a separate landing page with a short introduction and a *Get started* button that opens the application.

![Welcome page of the Streamlit app](docs/screenshots/app_welcome.png)

**Estimate page:** annual gas and electricity estimates, the range for 8 in 10 similar homes, and how each characteristic raises or lowers the estimate.

![Estimate page of the Streamlit app](docs/screenshots/app_estimate.png)

**Insights page:** test-set accuracy, the most important characteristics, the direction of effects and reliability by property type.

![Insights page of the Streamlit app](docs/screenshots/app_insights.png)


The app (`app/app.py`) opens on a separate Welcome page; *Get started* opens the application, which has three sections selected from the tabs under the header:

- **Welcome:** introduction and a *Get started* button (entry point).
- **Estimate:** enter the characteristics of a home (step 1), then see on a separate results view (step 2) annual gas and electricity estimates, an 80% prediction range, and a SHAP explanation showing how each characteristic raises or lowers the estimate. A warning appears for property types the model predicts less reliably.
- **Insights:** test-set accuracy, the most important characteristics and accuracy by property type.
- **About:** data source, licence, ethics approval and limitations.

The selected models (`models/gas_lightgbm.pkl`, `models/electricity_lightgbm.pkl`) and `models/app_metadata.json` are included in the repository, so the app runs without retraining once the requirements are installed.

## Data, licensing and limitations

- **Data:** NEED Anonymised Dataset 2025 (DESNZ), Open Government Licence v3.0. The raw data are not redistributed here; download instructions are provided.
- **Ethics:** anonymised secondary data only; no personal data are collected. Approved under Coventry University ethics application P197017.
- **Known limitations:** NEED contains no occupant behaviour data; consumption values outside DESNZ's published limits are removed; insulation flags record only scheme-installed measures since 2000.

Contains public sector information licensed under the Open Government Licence v3.0.

Use of AI
AI tool: [Claude]
Dates used: [14/12/2026] 
Purpose: [For Adding the test result into the docs files in the github repository. The analysis, models,development, results and conclusions are the author's own work. ]
