# Model Card — Conditional Robust Z-Score Anomaly Reference Baseline

## A. Model Identity
- **Model Name:** `conditional_z_baseline`
- **Model Family:** `anomaly_detection` (Statistical Reference Baseline)
- **Model Version:** `A30.1.0-conditional_z_baseline`
- **Experiment / Run Identifiers:** `A30` runs `07d57d22...` (`metr_la`) and `8befc5d0...` (`pems_bay`) under `roadguard/anomaly_detection/models`
- **Current Status:** **Evaluated — Secondary Reference Baseline (Alongside Primary `isolation_forest`)**

## B. Purpose
- **What it does:** Flags extreme statistical traffic speed deviations relative to per-sensor, hour-of-day, and weekday/weekend median/MAD profiles (`score_observations_with_model("conditional_z_baseline", ...)`).
- **Intended Task:** Interpretable univariate + local-change statistical baseline (`A30`/`A31`).

## C. Training Data
- **Datasets & Sources:** `metr_la` (`207` sensors) and `pems_bay` (`325` sensors), chronological splits (`A17`)
- **Time Period:** `METR-LA` `2012-03-01`–`2012-06-27`; `PEMS-BAY` `2017-01-01`–`2017-06-30` (`5-min` sampling)
- **Target Variable:** **None (Unsupervised — zero labeled crash/incident ground truth)**
- **Important Features:** `conditional_hour_zscore_z`, `clean_speed_change_z`, `local_rolling_zscore_z`

## D. Methodology
- **Algorithm:** Maximum absolute robust z-score across conditioned hour/sensor deviation, clean speed change, and local rolling z-score (`baseline_stats.npz`)
- **Thresholding:** Train valid 99th percentile (`metr_la` `4.890053`, `pems_bay` `4.197735` per A30)

## E. Evaluation (`A31` Unlabeled Stability & Regime Audit)
- **Labelled Classification Metrics:** **Not applicable** (no labeled incidents exist on `METR-LA`/`PEMS-BAY`)
- **METR-LA Test Flag Rate:** `1.2979%` (Early `1.3534%` / Late `1.2369%`; Rush `1.5865%` / OffPeak `1.1518%`; Slowdown/Drop share `100.0%`; Benign `>= 55 mph` FP `0.0%`)
- **PEMS-BAY Test Flag Rate:** `1.3760%` (Early `1.1475%` / Late `1.6045%`; Slowdown/Drop share `98.65%`; Benign `>= 55 mph` FP `0.0%`; Sensor max skew `17.642%`)
- **Synthetic Benchmark:** Fast (`0.07s` inference); `1.000` sensor max skew reaches `17.6%` on one PEMS-BAY detector.

## F. Artifacts
- **Model Binary:** None (non-parametric statistical baseline)
- **Preprocessing Artifact:** `models/anomaly/{metr_la,pems_bay}/baseline_stats.npz` & `feature_schema.json`
- **Evaluation Reports:** `reports/anomaly/anomaly_models_comparison.json`, `reports/anomaly/evaluation/a31_evaluation_report.json`

## G. Explainability
- **Supported Method:** Not registered in `A33`/`A36` (`RoadguardExplainer` targets `isolation_forest`).

## H. Limitations
- Unlabeled heuristic only; sensitive to per-sensor noisy baseline distributions (max single-sensor flag rate `17.64%` on `PEMS-BAY`).
- Excludes `0.0 mph` dropouts as outages rather than disruptions.

## I. Intended Use
- **Appropriate:** Lightweight statistical reference baseline in `A31` audits.
- **Unsupported:** Confirming traffic collisions or causal incidents.
