# ROADGUARD — Unified ML Evaluation Report

Generated At (UTC): `2026-12-08T12:07:21.961753+00:00` | Total Evaluations: `4`

| Task | Dataset | Split | Horizon | Model | Version | Key Metrics | Warnings |
|---|---|---|---:|---|---|---|---:|
| `accident_risk_classification` | `accident_prediction_india_kaggle` | `test` | — | `logistic_regression` | `A26.1.0-logreg` | ROC-AUC=0.647504, PR-AUC=0.467377, F1=0.4375, Brier=0.233 | 2 |
| `accident_risk_classification` | `accident_prediction_india_kaggle` | `test` | — | `logistic_regression@th=0.40` | `A26.1.0-logreg` | ROC-AUC=0.647504, PR-AUC=0.467377, F1=0.495868, Brier=0.233 | 2 |
| `accident_risk_classification` | `accident_prediction_india_kaggle` | `test` | — | `random_forest` | `A26.1.0-rf` | ROC-AUC=0.63821, PR-AUC=0.446407, F1=0.438356, Brier=0.231109 | 2 |
| `accident_risk_classification` | `accident_prediction_india_kaggle` | `test` | — | `xgboost` | `A26.1.0-xgb` | ROC-AUC=0.57969, PR-AUC=0.341137, F1=0.395062, Brier=0.241367 | 2 |
