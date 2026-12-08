# Model Card — Isolation Forest Traffic Anomaly Detector

## A. Model Identity
- **Model Name:** `isolation_forest` (`sklearn.ensemble.IsolationForest`)
- **Model Family:** `anomaly_detection`
- **Model Version:** `A30.1.0-isolation_forest`
- **Experiment / Run Identifiers:** `A30` runs `905caddb...` (`metr_la`), `ac0eb523...` (`pems_bay`); `A31` run `9270bce2...`; Artifact Bundles `anomaly_detection/isolation_forest/{metr_la,pems_bay}/A30.1.0-isolation_forest`
- **Current Status:** **Selected Primary for Production Anomaly Scoring & Event Emission (`A31` / `A32`)**

## B. Purpose
- **What it does:** Scores multivariate traffic speed observations for unusual deviations relative to historical sensor-hour baselines and emits structured A32 `AnomalyEvent` objects (`NORMAL`, `STATISTICAL_ANOMALY`, `POSSIBLE_TRAFFIC_DISRUPTION`, `SENSOR_OUTAGE_EXCLUDED`).
- **Intended Users & Use Cases:** Group C anomaly streams, frontend alerting dashboards, and Group B operational narrative context.

## C. Training Data
- **Datasets & Sources:** `metr_la` (`207` sensors) and `pems_bay` (`325` sensors), valid non-outage train observations (`traffic_speed > 0.0`)
- **Time Period:** `METR-LA` `2012-03-01`–`2012-05-23` train / `2012-06-04`–`2012-06-27` test; `PEMS-BAY` `2017-01-01`–`2017-05-07` train / `2017-05-25`–`2017-06-30` test
- **Target Variable:** **None (Unsupervised — zero labeled crash/incident ground truth)**
- **Important Features (`10`):** `traffic_speed_z`, `clean_speed_change_z`, `local_rolling_zscore_z`, `conditional_hour_zscore_z`, `rolling_std_z`, `prev_speed_change_z`, `hour_sin`, `hour_cos`, `is_weekend`, `is_rush_hour`

## D. Methodology
- **Algorithm:** `IsolationForest(n_estimators=100, max_samples=256, contamination=0.01, random_state=42)` on strided `150,000` train samples per dataset
- **Score & Threshold:** Negated `score_samples` (higher = shorter tree depth = more anomalous); p99 train thresholds (`metr_la`: `0.620345`, `pems_bay`: configured in `threshold_config.json`); `3`-step (`15 min`) temporal persistence required for `POSSIBLE_TRAFFIC_DISRUPTION`

## E. Evaluation (`A31` Unlabeled Audit & Synthetic Perturbation Benchmark)
- **Labelled Classification Metrics:** **Not evaluated / Not applicable** (zero incident labels exist on `METR-LA`/`PEMS-BAY`)
- **METR-LA Audit:** `Test Flag = 1.1558%` (Early `1.07%` / Late `1.25%`), `Slowdown+Drop Share = 96.72%`, `Benign >=55 mph FP = 0.0%`, `Sensor Med/Max = 0.695% / 8.068%`
- **PEMS-BAY Audit:** `Test Flag = 1.1806%` (Early `1.10%` / Late `1.26%`), `Slowdown+Drop Share = 85.64%`, `Benign >=55 mph FP = 0.01%`, `Sensor Med/Max = 0.796% / 8.855%`
- **Selection Rationale (`A31`):** Lowest benign free-flow false-positive candidate rate (`0.0%–0.01%` vs Autoencoder's `6.75%–7.43%`), balanced temporal drift, zero TensorFlow dependencies.

## F. Artifacts
- **Model Files (`~1.1 MB` each):** `models/anomaly/{metr_la,pems_bay}/isolation_forest/model.joblib`
- **Supporting Files:** `baseline_stats.npz`, `feature_schema.json`, `model_config.json`, `threshold_config.json`
- **Inference & Event Module:** `backend/app/ml/anomaly/events.py` (`AnomalyEventService`, `AnomalyEvent`, `A32.1.0`)

## G. Explainability
- **Supported Method:** `shap.TreeExplainer` (`mean_isolation_path_depth`, `tree_depth_edges`, `0.887 ms` cached latency, exact determinism `0.0`, seed stability `0.952–0.988`).
- **Direction Note:** Negative SHAP values shorten isolation path depth (`toward_anomaly`); positive values deepen paths (`toward_normal`). Refuses `SENSOR_OUTAGE_EXCLUDED` events cleanly.

## H. Limitations
- Cannot confirm crashes (`CONFIRMED_INCIDENT` hard-blocked in A32); `detection_confidence = null` and `road_segment_id = null`.
- Scores can decay during sustained flat depressed-speed plateaus after initial shock onset (documented in event warnings).
- Requires external telemetry filter for `0.0 mph` loop-detector dropouts.

## I. Intended Use
- **Appropriate:** Near-real-time statistical speed anomaly monitoring and candidate disruption flagging.
- **Unsupported:** Automated emergency dispatch, confirmed incident reporting, or causal crash attribution.
