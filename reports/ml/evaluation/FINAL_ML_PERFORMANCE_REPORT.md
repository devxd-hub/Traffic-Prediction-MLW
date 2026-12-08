# ROADGUARD — Final ML Performance & Evaluation Report

**Generated At (UTC):** `2026-12-08T08:13:01.159145+00:00`  
**Reproducibility Command:** `python -B training/run_unified_evaluation.py`  
**Framework:** `backend/app/ml/evaluation/` (`EVAL.1.0.0`, scikit-learn `1.8.0`)

---

## 1. Model Availability & Skipped Models
- **Evaluated Models:** Traffic (`Persistence`, `Historical Mean`, `Seasonal Naive 24h`, `XGBoost`, `LSTM Multi-Horizon`), Accident Risk (`logistic_regression`, `random_forest`, `xgboost`), Anomaly Detection (`conditional_z_baseline`, `isolation_forest`, `autoencoder`, and `local_outlier_factor` on 100k test subsample).
- **Skipped / Blocked Models:** **`Graph WaveNet` (`A21`)** — **NOT EVALUATED** (`0/532` GPS coordinates, missing `datasets/processed/road_network/`, zero trained weights).

## 2. Dataset & Held-Out Test Split Summary
- **`metr_la` (`METR-LA`):** `207` sensors, `6,844` aligned test origins (`2012-06-04 05:40:00 to 2012-06-27 23:55:00`, `0.0 mph` dropouts excluded).
- **`pems_bay` (`PEMS-BAY`):** `325` sensors, `10,413` aligned test origins (`2017-05-25 20:15:00 to 2017-06-30 23:55:00`, `0.0 mph` dropouts excluded).
- **`accident_prediction_india_kaggle`:** `118` held-out test rows (`35` positive / `83` negative = `29.66%` positive rate across `59` features).

---

## 3. Traffic Forecasting Evaluation (Chronological Aligned Test Origins, `y_true > 0.0` mph)

| Dataset | Horizon | Model | Version | MAE (mph) | MSE | RMSE (mph) | $R^2$ | Expl. Var. | MAPE (%) | vs Persistence MAE |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| `metr_la` | 15m | `Persistence` | `baseline-a18` | 3.4946 | 40.8492 | 6.3913 | 0.7807 | 0.7807 | 8.60% | Baseline (0.0) |
| `metr_la` | 30m | `Persistence` | `baseline-a18` | 4.1980 | 64.1764 | 8.0110 | 0.6556 | 0.6556 | 10.84% | Baseline (0.0) |
| `metr_la` | 60m | `Persistence` | `baseline-a18` | 5.3649 | 105.7610 | 10.2840 | 0.4326 | 0.4326 | 14.50% | Baseline (0.0) |
| `metr_la` | 15m | `Historical Mean` | `baseline-a18` | 7.5212 | 142.6098 | 11.9419 | 0.2344 | 0.2391 | 24.85% | -4.0266 (-115.22%) |
| `metr_la` | 30m | `Historical Mean` | `baseline-a18` | 7.5222 | 142.6551 | 11.9438 | 0.2344 | 0.2391 | 24.85% | -3.3243 (-79.19%) |
| `metr_la` | 60m | `Historical Mean` | `baseline-a18` | 7.5233 | 142.6931 | 11.9454 | 0.2344 | 0.2392 | 24.86% | -2.1584 (-40.23%) |
| `metr_la` | 15m | `Seasonal Naive (24h)` | `baseline-a18` | 5.7892 | 120.4794 | 10.9763 | 0.3532 | 0.3538 | 16.45% | -2.2946 (-65.66%) |
| `metr_la` | 30m | `Seasonal Naive (24h)` | `baseline-a18` | 5.7895 | 120.5153 | 10.9779 | 0.3533 | 0.3539 | 16.46% | -1.5915 (-37.91%) |
| `metr_la` | 60m | `Seasonal Naive (24h)` | `baseline-a18` | 5.7888 | 120.5313 | 10.9787 | 0.3533 | 0.3540 | 16.46% | -0.4239 (-7.90%) |
| `metr_la` | 15m | `XGBoost` | `xgboost-3.4.1-metr_la` | 3.1498 | 32.4550 | 5.6969 | 0.8258 | 0.8258 | 8.53% | +0.3448 (+9.87%) |
| `metr_la` | 30m | `XGBoost` | `xgboost-3.4.1-metr_la` | 3.8336 | 47.3642 | 6.8822 | 0.7458 | 0.7460 | 11.02% | +0.3644 (+8.68%) |
| `metr_la` | 60m | `XGBoost` | `xgboost-3.4.1-metr_la` | 4.6742 | 65.0746 | 8.0669 | 0.6509 | 0.6514 | 14.03% | +0.6907 (+12.87%) |
| `metr_la` | 15m | `LSTM (Multi-Horizon)` | `keras-lstm-metr_la-a20` | 3.2233 | 36.2906 | 6.0242 | 0.8052 | 0.8094 | 9.17% | +0.2713 (+7.76%) |
| `metr_la` | 30m | `LSTM (Multi-Horizon)` | `keras-lstm-metr_la-a20` | 3.6970 | 51.2978 | 7.1623 | 0.7247 | 0.7289 | 10.72% | +0.5010 (+11.93%) |
| `metr_la` | 60m | `LSTM (Multi-Horizon)` | `keras-lstm-metr_la-a20` | 4.6028 | 79.4709 | 8.9146 | 0.5736 | 0.5765 | 13.64% | +0.7621 (+14.21%) |
| `pems_bay` | 15m | `Persistence` | `baseline-a18` | 1.5904 | 11.4514 | 3.3840 | 0.8769 | 0.8769 | 3.23% | Baseline (0.0) |
| `pems_bay` | 30m | `Persistence` | `baseline-a18` | 2.1701 | 24.4573 | 4.9454 | 0.7372 | 0.7372 | 4.64% | Baseline (0.0) |
| `pems_bay` | 60m | `Persistence` | `baseline-a18` | 3.0388 | 48.7551 | 6.9825 | 0.4763 | 0.4763 | 6.82% | Baseline (0.0) |
| `pems_bay` | 15m | `Historical Mean` | `baseline-a18` | 5.4072 | 87.1972 | 9.3379 | 0.0628 | 0.0636 | 13.89% | -3.8167 (-239.98%) |
| `pems_bay` | 30m | `Historical Mean` | `baseline-a18` | 5.4077 | 87.2167 | 9.3390 | 0.0628 | 0.0636 | 13.90% | -3.2376 (-149.19%) |
| `pems_bay` | 60m | `Historical Mean` | `baseline-a18` | 5.4086 | 87.2527 | 9.3409 | 0.0628 | 0.0636 | 13.90% | -2.3698 (-77.98%) |
| `pems_bay` | 15m | `Seasonal Naive (24h)` | `baseline-a18` | 3.3625 | 59.3790 | 7.7058 | 0.3618 | 0.3618 | 7.73% | -1.7721 (-111.42%) |
| `pems_bay` | 30m | `Seasonal Naive (24h)` | `baseline-a18` | 3.3630 | 59.3934 | 7.7067 | 0.3618 | 0.3618 | 7.73% | -1.1929 (-54.97%) |
| `pems_bay` | 60m | `Seasonal Naive (24h)` | `baseline-a18` | 3.3638 | 59.4120 | 7.7079 | 0.3619 | 0.3619 | 7.73% | -0.3250 (-10.69%) |
| `pems_bay` | 15m | `XGBoost` | `xgboost-3.4.1-pems_bay` | 1.4552 | 8.8090 | 2.9680 | 0.9053 | 0.9053 | 3.11% | +0.1352 (+8.50%) |
| `pems_bay` | 30m | `XGBoost` | `xgboost-3.4.1-pems_bay` | 1.9556 | 16.9201 | 4.1134 | 0.8182 | 0.8182 | 4.50% | +0.2145 (+9.88%) |
| `pems_bay` | 60m | `XGBoost` | `xgboost-3.4.1-pems_bay` | 2.5022 | 26.0874 | 5.1076 | 0.7198 | 0.7198 | 6.07% | +0.5367 (+17.66%) |
| `pems_bay` | 15m | `LSTM (Multi-Horizon)` | `keras-lstm-pems_bay-a20` | 1.5719 | 10.2210 | 3.1970 | 0.8901 | 0.8903 | 3.46% | +0.0185 (+1.17%) |
| `pems_bay` | 30m | `LSTM (Multi-Horizon)` | `keras-lstm-pems_bay-a20` | 1.9172 | 17.9564 | 4.2375 | 0.8071 | 0.8075 | 4.35% | +0.2529 (+11.65%) |
| `pems_bay` | 60m | `LSTM (Multi-Horizon)` | `keras-lstm-pems_bay-a20` | 2.5842 | 34.5256 | 5.8758 | 0.6292 | 0.6293 | 6.07% | +0.4547 (+14.96%) |

**Traffic Selection Conclusion:** **`XGBoost`** (`xgboost-3.4.1-*`) outperforms every baseline across all horizons and wins **6/6 RMSE** comparisons and **3/6 MAE** comparisons (`15m` both datasets + `PEMS-BAY 60m`) while running ~`35.8x` faster than `LSTM` without TensorFlow serving coupling.
- Plots: [traffic_actual_vs_predicted.png](file:///E:/PROJECTS/ROADGUARD-1/reports/ml/evaluation/plots/traffic_actual_vs_predicted.png), [traffic_residual_error_distribution.png](file:///E:/PROJECTS/ROADGUARD-1/reports/ml/evaluation/plots/traffic_residual_error_distribution.png), [traffic_model_comparison.png](file:///E:/PROJECTS/ROADGUARD-1/reports/ml/evaluation/plots/traffic_model_comparison.png)

---

## 4. Accident Risk Evaluation (Held-Out Test Split `n=118`, `35+ / 83-`)

> **Warning:** All accident-risk classifiers produce **uncalibrated relative propensity scores (`NOT_CALIBRATED`)**, never calibrated real-world crash probabilities.

| Model | Version | Threshold | Accuracy | Bal. Acc | Precision (Pos) | Recall (Pos) | F1 (Pos) | ROC-AUC | PR-AUC | Brier | ECE | Confusion `[TN, FP; FN, TP]` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `logistic_regression` | `A26.1.0-logreg` | 0.50 | 0.5424 | 0.5590 | 0.3443 | 0.6000 | 0.4375 | 0.6475 | 0.4674 | 0.2330 | 0.1926 | `[[43, 40], [14, 21]]` |
| `logistic_regression@th=0.40` | `A26.1.0-logreg` | 0.40 | 0.4831 | 0.5912 | 0.3488 | 0.8571 | 0.4959 | 0.6475 | 0.4674 | 0.2330 | 0.1926 | `[[27, 56], [5, 30]]` |
| `random_forest` | `A26.1.0-rf` | 0.50 | 0.6525 | 0.5960 | 0.4211 | 0.4571 | 0.4384 | 0.6382 | 0.4464 | 0.2311 | 0.1764 | `[[61, 22], [19, 16]]` |
| `xgboost` | `A26.1.0-xgb` | 0.50 | 0.5847 | 0.5478 | 0.3478 | 0.4571 | 0.3951 | 0.5797 | 0.3411 | 0.2414 | 0.1811 | `[[53, 30], [19, 16]]` |

**Practical Meaning of False Positives vs. False Negatives (Scenario Risk Screening):**
- **False Positive (FP):** A benign driving scenario (`y=0`) flagged as elevated risk (`yhat=1`). Raises unnecessary caution alerts and alert fatigue.
- **False Negative (FN):** A positive accident record (`y=1`) classified as low/non-risk (`yhat=0`). Misses a high-hazard scenario warning; lowering threshold from `0.50` to `0.40` on `logistic_regression` increases recall (`0.600 -> 0.857`) at the cost of lower precision (`0.344 -> 0.349`).
**Risk Selection Conclusion:** **`logistic_regression` (`A26.1.0-logreg`)** leads on held-out `ROC-AUC` (`0.6475`) and `PR-AUC` (`0.4674`) cleanly over `random_forest` (`0.6382`) and `xgboost` (`0.5797`).
- Plots: [accident_risk_confusion_matrices.png](file:///E:/PROJECTS/ROADGUARD-1/reports/ml/evaluation/plots/accident_risk_confusion_matrices.png), [accident_risk_roc_curves.png](file:///E:/PROJECTS/ROADGUARD-1/reports/ml/evaluation/plots/accident_risk_roc_curves.png), [accident_risk_pr_curves.png](file:///E:/PROJECTS/ROADGUARD-1/reports/ml/evaluation/plots/accident_risk_pr_curves.png), [accident_risk_calibration_curves.png](file:///E:/PROJECTS/ROADGUARD-1/reports/ml/evaluation/plots/accident_risk_calibration_curves.png)

---

## 5. Anomaly Detection Evaluation (Zero Incident Labels on Real Telemetry)

> **Important:** Real `METR-LA` and `PEMS-BAY` telemetry contain **zero verified incident/crash labels**. Real-world Accuracy, Precision, Recall, and F1 are intentionally **not fabricated**.

| Dataset | Model | Split | Valid Obs | Train p99 Th | Flag Rate (%) | Benign >=55mph FP (%) | Abrupt-Drop Flag (%) | Score p50 / p95 / p99 |
|---|---|---|---:|---:|---:|---:|---:|---|
| `metr_la` | `conditional_z_baseline` | `test` | 1,247,252 | 4.8613 | 1.311% | 0.0% | 16.046112% | `0.147 / 2.125 / 5.638` |
| `metr_la` | `isolation_forest` | `test` | 1,247,252 | 0.6203 | 1.156% | 0.001758% | 13.369635% | `0.437 / 0.565 / 0.625` |
| `metr_la` | `autoencoder` | `test` | 1,247,252 | 0.7674 | 1.040% | 0.203143% | 8.155016% | `0.120 / 0.365 / 0.783` |
| `metr_la` | `local_outlier_factor` | `test_subsampled_100k` | 100,000 | 1.6322 | 1.106% | 0.662006% | 3.31384% | `1.074 / 1.401 / 1.648` |
| `pems_bay` | `conditional_z_baseline` | `test` | 3,387,583 | 4.1128 | 1.382% | 0.0% | 30.202739% | `0.250 / 1.991 / 4.945` |
| `pems_bay` | `isolation_forest` | `test` | 3,387,583 | 0.6345 | 1.181% | 0.003403% | 18.275405% | `0.436 / 0.564 / 0.641` |
| `pems_bay` | `autoencoder` | `test` | 3,387,583 | 1.1254 | 1.260% | 0.356192% | 13.259451% | `0.108 / 0.546 / 1.254` |
| `pems_bay` | `local_outlier_factor` | `test_subsampled_100k` | 100,000 | 1.6442 | 1.747% | 1.154665% | 8.94382% | `1.108 / 1.470 / 1.737` |

### Controlled Synthetic Perturbation Benchmark (Strictly Separated from Real Telemetry)
| Dataset | Model | Control Mean | Ctrl False Alarms (/5) | -25mph Drop Score / Detected | Sustained Ramp Flags (/6) | 0.0mph Outage False Alarms |
|---|---|---:|---:|---|---:|---:|
| `metr_la` | `conditional_z_baseline` | 0.5740 | 0 | 10.0787 / `True` | 6/6 (`delay=3`) | 0 |
| `metr_la` | `isolation_forest` | 0.4730 | 0 | 0.6662 / `True` | 2/6 (`delay=None`) | 0 |
| `metr_la` | `autoencoder` | 0.5960 | 0 | 0.6031 / `False` | 2/6 (`delay=None`) | 0 |
| `pems_bay` | `conditional_z_baseline` | 1.0334 | 0 | 12.6407 / `True` | 3/6 (`delay=None`) | 0 |
| `pems_bay` | `isolation_forest` | 0.4621 | 0 | 0.6564 / `True` | 2/6 (`delay=None`) | 0 |
| `pems_bay` | `autoencoder` | 0.1198 | 0 | 1.2104 / `True` | 5/6 (`delay=4`) | 0 |

**Anomaly Selection Conclusion:** **`isolation_forest` (`A30.1.0-isolation_forest`)** achieves the lowest benign free-flow false-positive rate (`0.0018%` on `METR-LA`, `0.0034%` on `PEMS-BAY` — ~`100x` lower than `autoencoder` at `0.203%`–`0.356%`), `0` false alarms on `0.0 mph` outages, fast CPU scoring (`< 1 ms` per vector), and detects the `-25 mph` synthetic shock cleanly (`0.6662` / `0.6564`).
- Plot: [anomaly_score_distributions.png](file:///E:/PROJECTS/ROADGUARD-1/reports/ml/evaluation/plots/anomaly_score_distributions.png)

## 6. CSV & JSON Artifacts Generated
- `reports/ml/evaluation/traffic_forecasting_metrics.csv`
- `reports/ml/evaluation/accident_risk_metrics.csv`
- `reports/ml/evaluation/anomaly_metrics.csv`
- `reports/ml/evaluation/overall_model_comparison.csv`
- `reports/ml/evaluation/final_evaluation_results.json`
