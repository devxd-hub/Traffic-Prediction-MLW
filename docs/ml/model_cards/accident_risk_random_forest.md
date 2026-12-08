# Model Card — Random Forest Accident Risk Classifier

## A. Model Identity
- **Model Name:** `random_forest` (`sklearn.ensemble.RandomForestClassifier`)
- **Model Family:** `accident_risk`
- **Model Version:** `A26.1.0-rf`
- **Experiment / Run Identifiers:** `A26` run `4b908bf2...` (`roadguard/accident_risk/baselines`); Artifact Bundle `accident_risk/random_forest/default/A26.1.0-rf`
- **Current Status:** **Evaluated — Baseline Comparator (Not Selected for Inference in A27)**

## B. Purpose
- **What it does:** Non-linear bagging ensemble comparator producing relative scenario risk scores from the 59-feature A25 accident-risk schema.

## C. Training Data
- **Dataset & Source:** `accident_prediction_india_kaggle` (`784` cleaned rows: `549` train / `117` val / `118` test, zero outcome leakage)
- **Geographical & Temporal Coverage:** **Not available** (no GPS/road IDs or real timestamps)
- **Target Variable & Features:** `accident_risk_label`; `59` model-ready features (`A25`)

## D. Methodology
- **Algorithm:** `RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=42)`
- **Preprocessing:** Identical A25/A5 frozen pipeline (`train.parquet` standardized matrix)

## E. Evaluation (`n=118` Held-Out Test Split, `A27`)
- **Test Metrics:** `ROC-AUC = 0.6382`, `PR-AUC = 0.4464`, `Brier = 0.2311`, `ECE = 0.1764`
- **Thresholds:** At `0.50`: `P=0.421 / R=0.457 / F1=0.438`; at val-selected `0.40`: `P=0.324 / R=0.971 / F1=0.486`
- **Calibration Status:** **`NOT_CALIBRATED`** (rejected in A27)
- **Comparison:** Slightly trails `logistic_regression` on ROC-AUC (`0.6382` vs `0.6475`) and PR-AUC (`0.4464` vs `0.4674`) with `562x` larger binary artifact (`754 KB` vs `1.3 KB`).

## F. Artifacts
- **Model File (`754,873 B`):** `models/accident_risk/baseline/random_forest/model.joblib`
- **Supporting Files:** `model_metadata.json`, `datasets/processed/accident_risk/` preprocessing & schemas, `reports/accident_risk/evaluation/evaluation_report.json`
- **Inference Module:** Available via A26 `load_trained_risk_model("random_forest")` / explainability engine (not selected as A28 default)

## G. Explainability
- **Supported Method:** `shap.TreeExplainer` (`class_1_score`, `A33`/`A36`), sharing `Spearman = 0.8043` global importance agreement with `XGBoost` vs `0.6066` with `LogisticRegression`.

## H. Limitations
- Inherits all `accident_prediction_india_kaggle` dataset size (`784` rows), noise, synthetic margin, and zero-GPS limitations.

## I. Intended Use
- **Appropriate:** Non-linear ensemble benchmark comparator and tree SHAP reference.
- **Unsupported:** Production calibrated probability prediction or real-world deployment.
