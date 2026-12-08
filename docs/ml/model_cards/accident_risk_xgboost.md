# Model Card — Constrained XGBoost Accident Risk Classifier

## A. Model Identity
- **Model Name:** `xgboost` (`xgboost.XGBClassifier`)
- **Model Family:** `accident_risk`
- **Model Version:** `A26.1.0-xgb`
- **Experiment / Run Identifiers:** `A26` run `114c674b...` (`roadguard/accident_risk/baselines`); Artifact Bundle `accident_risk/xgboost/default/A26.1.0-xgb`
- **Current Status:** **Evaluated — Baseline Comparator (Not Selected in A27)**

## B. Purpose
- **What it does:** Depth-regularized gradient-boosted comparator for the 59-feature A25 scenario risk task.

## C. Training Data
- **Dataset & Source:** `accident_prediction_india_kaggle` (`549` train / `117` val / `118` test)
- **Geographical & Temporal Coverage:** **Not available**
- **Target Variable & Features:** `accident_risk_label`; `59` features (`A25`)

## D. Methodology
- **Algorithm:** `XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0, scale_pos_weight=2.3476, random_state=42)`

## E. Evaluation (`n=118` Held-Out Test Split, `A27`)
- **Test Metrics:** `ROC-AUC = 0.5797`, `PR-AUC = 0.3411`, `Brier = 0.2414`, `ECE = 0.1811`
- **Thresholds:** At `0.50`: `P=0.348 / R=0.457 / F1=0.395`; at val-selected `0.40`: `P=0.330 / R=0.857 / F1=0.476`
- **Calibration Status:** **`NOT_CALIBRATED`**
- **Comparison:** Weakest test generalization among the 3 risk baselines (overfits small `n=549` noisy train rows compared to L2 `LogisticRegression`).

## F. Artifacts
- **Model File (`112,591 B`):** `models/accident_risk/baseline/xgboost/model.ubj`
- **Supporting Files:** `model_metadata.json`, `datasets/processed/accident_risk/` schemas & preprocessing, `reports/accident_risk/evaluation/evaluation_report.json`
- **Inference Module:** Available via `load_trained_risk_model("xgboost")` / explainability comparator (`RoadguardExplainer`)

## G. Explainability
- **Supported Method:** `shap.TreeExplainer` (`log_odds`, `A33`/`A36`), ranking `Driver_Age` (`0.1895`) and `Driver_Experience` (`0.1267`) highest; global `Spearman = 0.6018` vs `LogisticRegression`.

## H. Limitations
- Elevated variance/overfitting on `n=549` noisy tabular rows; lacks geographic/exposure inputs and calibration.

## I. Intended Use
- **Appropriate:** Comparator illustrating overfitting sensitivity of boosted trees on tiny noisy crash tables.
- **Unsupported:** Production risk scoring.
