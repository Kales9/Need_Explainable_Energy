---
title: "Mathematical Framework"
subtitle: "Explainable Machine Learning for Household Energy Consumption Prediction in England and Wales Using NEED"
author: "Shrushti Kale (17084606) — 7005SCN Individual Research Project"
---

# 1. Purpose of this document

This document defines the mathematics behind every stage of the project and states **how each equation is used**, **where it is implemented in the code**, and **which research question (RQ) or hypothesis (H) it answers**. It follows the order of the analysis pipeline: data → target → features → models → evaluation → hypothesis tests → explanations.

# 2. Notation and data

The data are the NEED Anonymised Dataset 2025 (Department for Energy Security and Net Zero [DESNZ], 2025): a stratified random sample of 50,000 domestic properties in England and Wales.

| Symbol | Meaning |
|---|---|
| $i = 1,\dots,n$ | a property (household) |
| $E_i$ | annual consumption of property $i$ in 2023, in kWh (gas is weather-corrected; both are rounded to the nearest 100 kWh) |
| $y_i = \ln(E_i)$ | modelling target (log consumption) |
| $\mathbf{x}_i \in \mathbb{R}^{p}$ | encoded feature vector of property $i$ |
| $f(\cdot)$ | a predictive model; $\hat{y}_i = f(\mathbf{x}_i)$ |
| $\hat{E}_i$ | prediction converted back to kWh |
| $\phi_{ij}$ | SHAP contribution of feature $j$ to the prediction for property $i$ |

**Records used.** Only records whose 2023 validation flag equals `V` (valid, based on meter readings) are kept. Flags `E` (estimated), `L` (below 1,000 kWh gas / 500 kWh electricity), `G` (above 50,000 kWh gas / 25,000 kWh electricity) and `O` (missing) are excluded. This gives 36,844 gas records and 45,459 electricity records. All valid gas records have gas as the main heating fuel, so `MAIN_HEAT_FUEL` is constant in the gas model and is dropped from it.

**Truncation.** Because DESNZ removes values outside these limits before publication, the observed target is truncated: $1{,}000 \le E_i \le 50{,}000$ kWh for gas. Models therefore cannot learn about very low or very high consumers, which is reported as a limitation.

**How it is used:** this fixes the population about which conclusions can be drawn (valid, metered homes in England and Wales within the published limits) and is reported as a limitation for external validity.

# 3. Target transformation

Household consumption is right-skewed: a few large homes use far more energy than the rest. A log transform makes the distribution closer to symmetric and turns multiplicative effects into additive ones:

$$y_i = \ln(E_i)$$

Predictions are made on the log scale and converted back to kWh:

$$\hat{E}_i = \exp(\hat{y}_i)\cdot \hat{S}, \qquad \hat{S} = \frac{1}{n}\sum_{i=1}^{n}\exp(y_i - \hat{y}_i)$$

$\exp(\hat{y}_i)$ alone estimates the *median* consumption, which systematically under-predicts the *mean*. $\hat{S}$ is Duan's (1983) smearing factor, estimated on the training data, which corrects this bias without assuming normal errors.

**How it is used:** all models are trained on $y_i$; all error metrics (Section 6) are computed on $\hat{E}_i$ in kWh, so results are reported in real-world units. Results are reported with and without smearing as a robustness check.

**Code:** `src/features.py → make_target()`, `src/evaluate.py → back_transform()`.

**Outlier treatment.** Extreme values are first removed by DESNZ (flags `L` and `G`, Section 2). Remaining outliers are identified on the log scale with Tukey's rule:

$$\text{outlier}_i = \mathbb{1}\left[\,y_i < Q_1 - k\cdot\text{IQR} \;\;\text{or}\;\; y_i > Q_3 + k\cdot\text{IQR}\,\right], \qquad \text{IQR} = Q_3 - Q_1$$

With $k = 1.5$, 2.77% of gas homes (mostly very low users) and 0.75% of electricity homes are flagged; with $k = 3$ none are. Because these are valid meter readings rather than errors, they are **kept** in the main analysis, and the models are re-evaluated without them as a **sensitivity analysis**. Removing genuine low or high users would make the model look better than it is for the homes policymakers most need to identify.

**Code:** `src/data_prep.py → outlier_mask()`.

# 4. Feature encoding

Each property is described by 12 characteristics. They are encoded as follows:

| Type | Features | Encoding |
|---|---|---|
| Ordered bands | `PROP_AGE_BAND` (1–4), `FLOOR_AREA_BAND` (1–5), `COUNCIL_TAX_BAND` (A–I), `EPC` (A/B–F/G), deprivation band (1–5) | integer scores preserving order; `No EPC` kept as its own indicator |
| Nominal | `PROP_TYPE` (6), `REGION` (10) | one-hot (dummy) variables |
| Binary | `LI_FLAG`, `CWI_FLAG`, `PV_FLAG`, `MAIN_HEAT_FUEL` | 0/1 |
| Three-level | `CONSERVATORY_FLAG` (yes / no / unknown) | one-hot; blank means *unknown* (81.5% of homes) |

**Interpretation of the insulation flags.** `LI_FLAG` and `CWI_FLAG` record only insulation installed **under a government scheme since 2000**; a value of 0 does not mean the home is uninsulated. Their estimated effects are therefore effects of *scheme-installed* measures and are interpreted with care.

Deprivation is recorded in two separate columns (`IMD_BAND_ENG`, `IMD_BAND_WALES`) because the indices are produced by different governments. They are merged into one deprivation band $D_i = \text{IMD\_ENG}_i$ if $i$ is in England, else $\text{IMD\_WALES}_i$. Because the two indices are not strictly comparable, the region variable is always kept alongside $D_i$.

One-hot encoding of a nominal variable with $K$ categories creates $K-1$ dummy columns:

$$x_{ik} = \mathbb{1}[\,\text{category}_i = k\,], \qquad k = 2,\dots,K$$

**How it is used:** the encoded vector $\mathbf{x}_i$ is the input to every model. For explanations (Section 8), the SHAP values of all dummy columns that come from the same original variable are **summed**, so each of the 12 original characteristics receives one importance score.

**Code:** `src/features.py → build_preprocessor()`.

# 5. Models

All models learn a function $f$ that minimises the squared error on the log scale:

$$\hat{f} = \arg\min_{f}\ \frac{1}{n}\sum_{i=1}^{n}\left(y_i - f(\mathbf{x}_i)\right)^2$$

They differ in which family of functions $f$ is allowed to be.

## 5.1 Linear Regression (interpretable baseline)

$$y_i = \beta_0 + \boldsymbol{\beta}^{\top}\mathbf{x}_i + \varepsilon_i, \qquad \hat{\boldsymbol{\beta}} = (\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{X}^{\top}\mathbf{y}$$

Because the target is in logs, a one-unit change in feature $j$ multiplies predicted consumption by $e^{\beta_j}$, i.e. changes it by approximately $100\,(e^{\beta_j}-1)\%$.

**How it is used:** the baseline for H1, and an independent, directly interpretable ranking of drivers that the SHAP results (Section 8) are compared against. Its limitation, that it cannot represent interactions unless they are specified by hand, is exactly what the tree models address.

## 5.2 Random Forest

A regression tree partitions feature space into regions $R_1,\dots,R_T$ and predicts the mean of the training targets in each region. At each node, the split $s$ is chosen to maximise the reduction in squared error:

$$\Delta(s) = \sum_{i \in \text{node}}(y_i-\bar{y})^2 - \left[\sum_{i \in L}(y_i-\bar{y}_L)^2 + \sum_{i \in R}(y_i-\bar{y}_R)^2\right]$$

A random forest averages $B$ trees, each grown on a bootstrap sample with a random subset of features considered at each split (Breiman, 2001):

$$f_{\text{RF}}(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} T_b(\mathbf{x})$$

**How it is used:** averaging many de-correlated trees reduces variance; the forest captures interactions (e.g. old *and* uninsulated homes) automatically.

## 5.3 Gradient boosting: XGBoost and LightGBM

Boosting builds the model additively, each new tree $h_m$ correcting the errors of the current model, scaled by the learning rate $\eta$ (Friedman, 2001):

$$F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta\, h_m(\mathbf{x})$$

XGBoost adds a penalty on tree complexity to the loss (Chen & Guestrin, 2016):

$$\mathcal{L} = \sum_{i=1}^{n}\ell\left(y_i,\hat{y}_i\right) + \sum_{m}\Omega(h_m), \qquad \Omega(h) = \gamma T + \tfrac{1}{2}\lambda\lVert \mathbf{w}\rVert^2$$

where $T$ is the number of leaves and $\mathbf{w}$ the leaf values. Using first- and second-order derivatives of the loss, $g_i$ and $h_i$, the optimal value of leaf $t$ is

$$w_t^{*} = -\frac{\sum_{i \in I_t} g_i}{\sum_{i \in I_t} h_i + \lambda}$$

For squared error, $g_i = \hat{y}_i - y_i$ and $h_i = 1$, so $w_t^*$ is a *shrunken* average of the residuals in leaf $t$: larger $\lambda$ pulls leaf values towards zero and limits overfitting. LightGBM optimises the same objective but builds trees leaf-wise using histogram-binned features (Ke et al., 2017), which is faster on large data.

**How it is used:** these are the "tree-based ensembles" in RQ2 and H1. $\eta$, $\lambda$, $\gamma$, tree depth and the number of trees are the hyperparameters tuned in Section 5.4.

**Code (5.1–5.3):** `src/models.py → make_pipeline()`.

## 5.4 Hyperparameter tuning

For hyperparameters $\theta$, the tuned value minimises the cross-validated error on the training set only:

$$\theta^{*} = \arg\min_{\theta}\ \frac{1}{K}\sum_{k=1}^{K}\text{MAE}_{k}(\theta)$$

with $K = 5$ folds and randomised search over $\theta$ (30 candidate settings for XGBoost and LightGBM, 15 for the slower Random Forest). During tuning, MAE is measured on the log scale, $\frac{1}{n}\sum|y_i-\hat{y}_i|$, which is a *relative* error, so small and large homes count equally. The test set (20%) is never used for tuning.

**Model selection.** The best ensemble is the one with the lowest cross-validated MAE on the training set; the test set is used only once, for the final evaluation, so the reported test results are not optimistically biased.

**Code:** `src/models.py → tune()`.

# 6. Evaluation metrics (RQ1, RQ2, RQ4)

All metrics are computed in kWh on held-out data:

$$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}\left|E_i-\hat{E}_i\right|, \qquad \text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(E_i-\hat{E}_i\right)^2}, \qquad R^2 = 1-\frac{\sum_{i}(E_i-\hat{E}_i)^2}{\sum_{i}(E_i-\bar{E})^2}$$

* **MAE**: typical error per home in kWh, easy to interpret; the primary metric.
* **RMSE**: penalises large errors more heavily; a large RMSE/MAE ratio signals occasional big misses.
* **$R^2$**: share of the variation in consumption explained by the model.

**Generalisation across groups (RQ4).** For each group $g$ (each region, each property type):

$$\text{MAE}_g = \frac{1}{n_g}\sum_{i \in g}\left|E_i-\hat{E}_i\right|$$

A model generalises well if $\text{MAE}_g$ is similar across groups; large differences show where the model is less reliable (and which homes it may treat unfairly).

**Code:** `src/evaluate.py → metrics()`, `group_metrics()`.

# 7. Hypothesis tests

## H1: ensembles beat the linear baseline

Repeated cross-validation (5 folds × 5 repeats) gives $J = 25$ paired scores. For each fold $k$:

$$d_k = \text{MAE}_{\text{LR},k} - \text{MAE}_{\text{ensemble},k}$$

where "ensemble" is the model selected in Section 5.4, and both models are retrained on exactly the same folds of the training set.

The **Wilcoxon signed-rank test** (Wilcoxon, 1945) ranks the absolute differences $|d_k|$ and sums the ranks of the positive ones:

$$W^{+} = \sum_{k:\,d_k>0} \operatorname{rank}\left(|d_k|\right)$$

$H_0$: the median of $d_k$ is 0; $H_1$: the median is greater than 0 (one-sided, $\alpha = 0.05$). It is used instead of a $t$-test because it does not assume that the differences are normally distributed.

**Limitation and robustness check.** Folds from repeated CV share training data, so the 25 differences are not fully independent, which makes standard tests over-confident. As a robustness check, the **corrected resampled $t$-test** (Nadeau & Bengio, 2003) is also reported:

$$t = \frac{\bar{d}}{\sqrt{\left(\dfrac{1}{J} + \dfrac{n_{\text{test}}}{n_{\text{train}}}\right)\hat{\sigma}_d^{2}}}$$

H1 is supported only if both tests agree. This is discussed in the report as a validity consideration.

**Code:** `src/stats_tests.py → wilcoxon_h1()`, `corrected_t_h1()`.

## H2: floor area is the strongest predictor

Global importance of original feature $j$ is the mean absolute SHAP value (Section 8), after summing over its dummy columns:

$$I_j = \frac{1}{n}\sum_{i=1}^{n}\left|\phi_{ij}\right|$$

H2 is supported if $I_{\text{floor area}}$ is the largest $I_j$ for the gas model. Stability is checked with bootstrap confidence intervals (resampling homes 1,000 times).

## H3: the two explanation methods agree

Features are ranked by SHAP importance $I_j$ and by permutation importance $\text{PI}_j$ (Section 8.2). Agreement is measured with **Spearman's rank correlation** (Spearman, 1904):

$$\rho = 1 - \frac{6\sum_{j=1}^{q} r_j^{2}}{q\,(q^{2}-1)}$$

where $r_j$ is the difference between feature $j$'s two ranks and $q$ is the number of features. H3 is supported if $\rho \ge 0.7$ (strong agreement).

**Code:** `src/stats_tests.py → spearman_h3()`.

# 8. Explainability (RQ3)

## 8.1 SHAP values

SHAP assigns each feature its **Shapley value** from cooperative game theory (Shapley, 1953; Lundberg & Lee, 2017): the average change in the prediction when feature $j$ is added, over all possible orders of adding features. For feature set $F$ with $|F| = q$:

$$\phi_{ij} = \sum_{S \subseteq F\setminus\{j\}} \frac{|S|!\,(q-|S|-1)!}{q!}\left[f_{S\cup\{j\}}(\mathbf{x}_i) - f_{S}(\mathbf{x}_i)\right]$$

The contributions add up exactly to the prediction (local accuracy):

$$f(\mathbf{x}_i) = \phi_0 + \sum_{j=1}^{q}\phi_{ij}, \qquad \phi_0 = \mathbb{E}\bigl[f(\mathbf{x})\bigr]$$

Computing the sum directly is exponential in $q$, so **TreeSHAP** is used, which computes exact values for tree models in polynomial time (Lundberg et al., 2020).

**Interpretation on the log scale.** Because $f$ predicts $\ln E$, contributions are multiplicative in kWh:

$$\hat{E}_i \propto e^{\phi_0}\prod_{j} e^{\phi_{ij}}$$

so $\phi_{ij} = 0.10$ means feature $j$ raises this home's predicted consumption by about $e^{0.10}-1 \approx 10.5\%$.

**How it is used:**

* **Global** (RQ3, H2): $I_j$ ranks the drivers of consumption across all homes (summary plot).
* **Local** (Streamlit app): for one home, the $\phi_{ij}$ values explain *why* its prediction is high or low (waterfall plot). These are converted into percentage effects for non-technical users.
* **Dependence plots**: $\phi_{ij}$ against feature values show how an effect changes, e.g. across floor-area bands.

**Code:** `src/explain.py → shap_values()`, `global_importance()`.

## 8.2 Permutation importance

The importance of feature $j$ is the increase in test error when its values are randomly shuffled, which breaks its link with the target (Breiman, 2001; Fisher et al., 2019):

$$\text{PI}_j = \frac{1}{R}\sum_{r=1}^{R}\left[\text{MAE}\left(\mathbf{X}^{(j,r)}_{\text{test}}\right) - \text{MAE}\left(\mathbf{X}_{\text{test}}\right)\right]$$

where $\mathbf{X}^{(j,r)}$ is the test data with column $j$ (all of its dummy columns together) shuffled in repetition $r$, with $R = 10$.

**How it is used:** an independent, model-agnostic check on SHAP (H3). The two methods answer slightly different questions: SHAP measures how much a feature *moves predictions*; PI measures how much the model *relies on it for accuracy*. Agreement increases confidence; disagreement is analysed (often caused by correlated features such as floor area and council tax band).

**Code:** `src/explain.py → permutation_importance()`.

## 8.3 Prediction range for a single home (Streamlit app)

A single estimate hides how much homes with the same characteristics differ. The app therefore also reports an 80% prediction range. Out-of-fold residuals are computed on the training set with 5-fold cross-validation, so that each residual comes from a model that did not see that home:

$$r_i = y_i - \hat{y}_i^{(-k(i))}, \qquad i \in \text{train}$$

where $\hat{y}_i^{(-k(i))}$ is the prediction from the model trained without the fold containing home $i$. With $q_{0.10}$ and $q_{0.90}$ the 10th and 90th percentiles of $r_i$, the range for a new home is

$$\left[\, e^{\hat{y} + q_{0.10}},\; e^{\hat{y} + q_{0.90}} \,\right]$$

The range is built on the log scale, so it is asymmetric in kWh (wider above the estimate than below). Its **coverage**, the share of test homes whose actual consumption falls inside it, is checked on the test set overall and by property type. The point estimate shown in the app is $\hat{E} = e^{\hat{y}}\hat{S}$ (Section 3), and the explanation is the local SHAP decomposition of Section 8.1 expressed as $100(e^{\phi_{ij}}-1)\%$.

**How it is used:** communicates uncertainty to app users ("about 8 in 10 similar homes use between … and … kWh") and shows for which property types the model is less reliable (RQ4, fairness).

**Code:** `src/predict.py → residual_quantiles()`, `predict_home()`, `coverage()`.

# 9. Summary: equation → use → code → research question

| Section | Equation | Used for | Code | RQ / H |
|---|---|---|---|---|
| 3 | $y = \ln E$, smearing $\hat{S}$ | handle skew; unbiased kWh predictions | `features.make_target`, `evaluate.back_transform` | all |
| 4 | one-hot / ordinal encoding | model inputs; group SHAP by variable | `features.build_preprocessor` | all |
| 5 | least-squares objective | common training goal | `models.make_pipeline` | RQ1 |
| 5.1 | OLS $\hat{\boldsymbol\beta}$ | interpretable baseline | `models.make_pipeline` | RQ2, H1 |
| 5.2 | split gain $\Delta(s)$, forest average | Random Forest | `models.make_pipeline` | RQ2 |
| 5.3 | $F_m$, $\Omega$, $w^*$ | XGBoost / LightGBM | `models.make_pipeline` | RQ2, H1 |
| 5.4 | $\theta^*$ | hyperparameter tuning | `models.tune` | RQ1 |
| 6 | MAE, RMSE, $R^2$, MAE$_g$ | accuracy and generalisation | `evaluate.metrics`, `evaluate.group_metrics` | RQ1, RQ4 |
| 7 | $W^+$, corrected $t$ | test H1 | `stats_tests` | H1 |
| 7 | $I_j$ | test H2 | `explain.global_importance` | H2 |
| 7 | Spearman $\rho$ | test H3 | `stats_tests.spearman_h3` | H3 |
| 8.1 | Shapley $\phi_{ij}$, additivity | global and local explanations | `explain.shap_values` | RQ3 |
| 8.2 | $\text{PI}_j$ | independent check on SHAP | `explain.permutation_importance` | RQ3, H3 |
| 8.3 | residual quantiles $q_{0.10}, q_{0.90}$ | 80% prediction range in the app | `predict.residual_quantiles`, `predict.predict_home` | RQ1, RQ4 |

# References

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794). Association for Computing Machinery. https://doi.org/10.1145/2939672.2939785

Department for Energy Security and Net Zero. (2025). *National Energy Efficiency Data-Framework (NEED): Anonymised data 2025* [Data set]. GOV.UK. https://www.gov.uk/government/statistics/national-energy-efficiency-data-framework-need-anonymised-data-2025

Duan, N. (1983). Smearing estimate: A nonparametric retransformation method. *Journal of the American Statistical Association, 78*(383), 605–610. https://doi.org/10.1080/01621459.1983.10478017

Fisher, A., Rudin, C., & Dominici, F. (2019). All models are wrong, but many are useful: Learning a variable's importance by studying an entire class of prediction models simultaneously. *Journal of Machine Learning Research, 20*(177), 1–81.

Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189–1232. https://doi.org/10.1214/aos/1013203451

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. In *Advances in Neural Information Processing Systems 30* (pp. 3146–3154). Curran Associates.

Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence, 2*(1), 56–67. https://doi.org/10.1038/s42256-019-0138-9

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In *Advances in Neural Information Processing Systems 30* (pp. 4765–4774). Curran Associates.

Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*(3), 239–281. https://doi.org/10.1023/A:1024068626366

Shapley, L. S. (1953). A value for n-person games. In H. W. Kuhn & A. W. Tucker (Eds.), *Contributions to the theory of games* (Vol. 2, pp. 307–317). Princeton University Press.

Spearman, C. (1904). The proof and measurement of association between two things. *The American Journal of Psychology, 15*(1), 72–101. https://doi.org/10.2307/1412159

Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin, 1*(6), 80–83. https://doi.org/10.2307/3001968
