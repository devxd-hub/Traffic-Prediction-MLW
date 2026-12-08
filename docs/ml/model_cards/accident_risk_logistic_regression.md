# Model Card — Logistic Regression Accident Risk Classifier

## A. Model Identity
- **Model Name:** `logistic_regression` (`sklearn.linear_model.LogisticRegression`)
- **Model Family:** `accident_risk`
- **Model Version:** `A26.1.0-logreg`
- **Experiment / Run Identifiers:** `A26` run `d946e165...` (`roadguard/accident_risk/baselines`), `A27` run `437526bf...` (`roadguard/accident_risk/evaluation`); Artifact Bundle `accident_risk/logistic_regression/default/A26.1.0-logreg`
- **Current Status:** **Selected Primary for Scenario Risk Inference (`A27` / `A28`), with Mandatory Uncalibrated Warning**

## B. Purpose
- **What it does:** Produces a **relative scenario risk propensity score** in `[0, 1]` and relative tier (`LOW` / `MODERATE` / `HIGH`) conditioned on 12 driver/road/weather scenario inputs.
- **Intended Users & Use Cases:** Group C API scenario screening tools and Group B narrative context (strictly relative comparison, never true crash probability).

## C. Training Data
- **Dataset & Source:** `accident_prediction_india_kaggle` (`dataset_traffic_accident_prediction1.csv`, `840` raw -> `784` cleaned rows after quarantine/dedup in `A4` & `A25`, `234` positive / `550` negative, `29.85%` base rate)
- **Geographical & Temporal Coverage:** **Not available** (anonymized tabular Kaggle snapshot lacks city/GPS/road IDs and calendar timestamps)
- **Dataset Size:** `549` train / `117` val / `118` test (`70/15/15` stratified)
- **Target Variable:** `accident_risk_label` (renamed from `Accident` in A24; `Accident_Severity` excluded due to post-outcome leakage)
- **Important Features (`59` model-ready standardized/one-hot columns from 12 raw fields):** `Traffic_Density`, `Speed_Limit`, `Number_of_Vehicles`, `Driver_Alcohol`, `Driver_Age`, `Driver_Experience`, `flag_speed_outlier`, missingness flags (`*_was_missing`), cyclical time estimates, adverse flags (`is_low_visibility`, `is_adverse_road_condition`), and one-hot encodings

## D. Methodology
- **Algorithm:** L2-regularized `LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", solver="lbfgs", random_state=42)`
- **Preprocessing:** A25 feature engineering + A5 train-only standard scaling and frozen median/`"Unknown"` imputation (`imputation_medians_train_only.json`, `preprocessing_metadata.json`)

## E. Evaluation (`n=118` Held-Out Test Split)
- **Test Metrics (`A27`):** `ROC-AUC = 0.6475`, `PR-AUC = 0.4674`, `Brier = 0.2330`, `ECE = 0.1905`
- **Operating Thresholds:** At default `0.50`: `P=0.344 / R=0.600 / F1=0.438`. At val-selected `0.40`: `P=0.349 / R=0.857 / F1=0.496`.
- **Calibration Status:** **`NOT_CALIBRATED`** — post-hoc Platt/Isotonic calibration explicitly rejected by A27 sufficiency gate (`n_val=117` yielded negative Platt slope / worsened generalization).
- **Comparison (`A27`):** Outperforms Random Forest (`0.6382` ROC-AUC) and XGBoost (`0.5797` ROC-AUC) with zero overfitting gap.

## F. Artifacts
- **Model File (`1,343 B`):** `models/accident_risk/baseline/logistic_regression/model.joblib`
- **Supporting Files:** `model_metadata.json`, `datasets/processed/accident_risk/preprocessing_metadata.json`, `imputation_medians_train_only.json`, `schemas/feature_schema.json`, `reports/accident_risk/evaluation/evaluation_report.json`
- **Inference Module:** `backend/app/ml/accident_risk/inference.py` (`AccidentRiskEngine`, `AccidentRiskRequest`, `AccidentRiskPrediction`, `5.53 ms` load / `17.874 ms` infer)

## G. Explainability
- **Supported Method:** `shap.LinearExplainer` (`log_odds`, train Independent masker `n >= 300`, `0.0` additivity error, `23.48 ms` cached latency) standardized via `A36.1.0`.
- **Limitations:** Cross-model rank agreement against XGBoost is moderate (`Spearman = 0.6018`); imputed rows split credit equally between `*_was_missing` and `*_Unknown`; small backgrounds (`n=120`) increase variance (`0.9387` vs `0.9824` at `n=300`).

## H. Limitations
- Trained on a small (`784` rows), synthetic-origin / noisy tabular dataset without exposure denominators, road geometry, or real timestamps (`road_or_geographical_identifier = None`).
- Weak discrimination (`ROC-AUC 0.6475`) and **uncalibrated** scores; multi-factor scenario perturbations can exhibit counter-intuitive negative weight compensation (`A35`).

## I. Intended Use
- **Appropriate:** Exploratory relative scenario risk comparison clearly labeled `NOT_CALIBRATED`.
- **Unsupported:** Predicting calibrated accident probabilities, insurance pricing, emergency dispatch, or attributing causal blame.
- **Maintenance:** Selected baseline `A26.1.0-logreg`; governed by `ArtifactManager`.
