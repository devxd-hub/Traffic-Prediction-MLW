# ROADGUARD — Model Explainability Architecture & Analysis (A33)

**Task:** Master Taskbook **A33 — Model Explainability**  
**Module:** `backend/app/explainability/` (`schemas.py`, `explainer.py`, `__init__.py`)  
**Reports & Visuals:** `reports/explainability/global_explainability_summary.json` and `reports/explainability/plots/`  
**Schema Version:** `A33.1.0`

---

## 1. Audited Model Inventory & Explainability Eligibility Matrix

Every model across ROADGUARD's three ML domains was inspected directly against saved artifacts and preprocessing schemas before building any explainer. Untrained, blocked, or computationally unsuitable models were **explicitly excluded** and raise `UnsupportedModelError` if requested.

| Model Key | Domain & Dataset | Artifact Verified | Explainability Decision | Method & Output Space | Rationale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `traffic_xgboost` | Traffic Forecasting (`metr_la`, `pems_bay`; `15m`, `30m`, `60m`) | Yes (`models/traffic/xgboost/.../xgb_horizon_{15,30,60}min.ubj`) | **Supported (A22 Selected Primary)** | `shap.TreeExplainer` — exact speed (`mph`) | Selected production forecaster; exact additive SHAP over all 17 engineered features in sub-millisecond local latency. |
| `accident_risk_logistic_regression` | Accident Risk (`accident_prediction_india_kaggle`) | Yes (`models/accident_risk/baseline/logistic_regression/model.joblib`) | **Supported (A27/A28 Selected Primary)** | `shap.LinearExplainer` — `log_odds` | Selected primary baseline; analytical LinearSHAP with train background `masker` over exact 59 standardized features (`0.0` additivity error). |
| `accident_risk_random_forest` | Accident Risk baseline comparator | Yes (`models/accident_risk/baseline/random_forest/model.joblib`) | **Supported (Comparator)** | `shap.TreeExplainer` — `class_1_score` | Allows tree vs linear global rank auditing over exact 59-feature schema. |
| `accident_risk_xgboost` | Accident Risk baseline comparator | Yes (`models/accident_risk/baseline/xgboost/model.ubj`) | **Supported (Comparator)** | `shap.TreeExplainer` — `log_odds` margin | Allows boosted tree vs linear global rank auditing over exact 59-feature schema. |
| `anomaly_isolation_forest` | Traffic Anomaly (`metr_la`, `pems_bay`) | Yes (`models/anomaly/{ds}/isolation_forest/model.joblib`) | **Supported (A31 Selected Primary)** | `shap.TreeExplainer` — `mean_isolation_path_depth` (`tree_depth_edges`) | Selected anomaly scorer; exact tree-path SHAP over 10 anomaly features (`negative SHAP` = shorter isolation path = stronger anomaly push). |
| `traffic_graph_wavenet` | Traffic Forecasting (A21) | **No** (never trained; `BLOCKED`) | **Excluded (`UnsupportedModelError`)** | — | Zero model artifacts or checkpoints exist (`A21 BLOCKED`). |
| `traffic_lstm` | Traffic Forecasting (A20) | Yes (`lstm_multihorizon.keras`) | **Excluded (`UnsupportedModelError`)** | — | Takes 3D `(12, 11)` sequences, was rejected in A22, requires `KERAS_HOME` sandbox isolation, and yields noisy/expensive recurrent Kernel/Gradient attributions. |
| `anomaly_autoencoder` | Traffic Anomaly (A30) | Yes (`autoencoder/model.keras`) | **Excluded (`UnsupportedModelError`)** | — | Symmetric MSE reconstruction lacks clean additive directional attribution and is TF-coupled; rejected in favor of IsolationForest (A31). |
| `anomaly_local_outlier_factor` | Traffic Anomaly (A30) | Yes (`local_outlier_factor/model.joblib`) | **Excluded (`UnsupportedModelError`)** | — | Non-parametric k-NN density rejected in A31 (`O(N_ref * N_eval)` runtime); KernelSHAP over neighbor distances is prohibitively slow. |

---

## 2. Reusable Inference & Explanation Architecture

`RoadguardExplainer` (`backend/app/explainability/explainer.py`) guarantees exact schema and preprocessing parity with production inference:

1. **Zero Training-Time Refitting & Zero Test-Split Leakage:**
   - Traffic backgrounds and global summaries sample strictly from `datasets/processed/traffic_forecasting/splits/{dataset_id}_train.npz`, excluding `0.0 mph` dropouts (`origin_is_zero == 0`) via `build_feature_matrix_for_slice(...)` and `build_anomaly_feature_slice(...)`.
   - Accident-risk LinearSHAP maskers and global summaries sample strictly from `datasets/processed/accident_risk/splits/train.parquet`.
   - Validation and test splits are **never** touched during explainer calibration.
2. **Identical Preprocessing & Prediction-ID Linkage:**
   - `explain_traffic_local(request)` calls `TrafficForecastEngine.predict(request)` and `_prepare_single_input(request, bundle)` directly, linking `LocalExplanation.prediction_id == ForecastPrediction.prediction_id`.
   - `explain_risk_local(request)` reuses `_validate_and_normalize_row`, `_add_pre_prediction_features`, `art.transformer.transform`, and `extract_feature_matrix`, preserving `AccidentRiskPrediction.prediction_id`, `decision_threshold`, and `NOT_CALIBRATED` metadata.
   - `explain_anomaly_local(event, feature_vector)` links directly to `AnomalyEvent.event_id`, validates the 10-element `ANOMALY_FEATURE_NAMES` vector, and strictly refuses `SENSOR_OUTAGE_EXCLUDED` zero-speed dropout records (`ExplainabilityValidationError`).
3. **Strict Separation of Scopes (`GlobalExplanation` vs `LocalExplanation`):**
   - `GlobalExplanation` (`explanation_scope="global"`) aggregates `mean(|SHAP|)`, `mean(SHAP)`, and `std(|SHAP|)` over `n=400` training observations to describe overall feature sensitivity.
   - `LocalExplanation` (`explanation_scope="local"`) ties exact per-prediction `base_value`, `shap_sum`, `explained_output_value`, verified `additivity_error`, and ranked positive/negative `FeatureContribution` entries to a single `prediction_id` / `event_id`.

---

## 3. Empirical Global & Local Findings (`n=400` Train Background)

Generated cleanly via `training/explainability/generate_explainability_reports.py`:

### 3.1 Traffic Speed Forecasting (`XGBoost`, `mph`)

| Dataset | Horizon | Top Global Features (`mean(|SHAP|)` in mph) | Interpretation |
| :--- | :--- | :--- | :--- |
| `metr_la` | `15 min` | `traffic_speed` (`5.176`), `speed_lag_1` (`2.028`), `speed_rolling_mean` (`0.730`), `hour_cos` (`0.687`), `speed_lag_2` (`0.396`) | Short-term autoregression dominates near-horizon prediction (`traffic_speed` + `speed_lag_1`). |
| `metr_la` | `30 min` | `traffic_speed` (`4.519`), `speed_lag_1` (`1.821`), `hour_cos` (`1.080`), `speed_rolling_mean` (`0.633`), `sensor_index` (`0.628`) | Cyclical time-of-day (`hour_cos`) and spatial identity (`sensor_index`) gain weight as horizon doubles. |
| `metr_la` | `60 min` | `traffic_speed` (`3.674`), `hour_cos` (`1.564`), `speed_lag_1` (`1.517`), `sensor_index` (`1.101`), `hour_sin` (`0.847`) | One-hour forecasts depend substantially more on diurnal profile (`hour_cos`/`hour_sin`) and corridor prior (`sensor_index`). |
| `pems_bay` | `15 min` | `traffic_speed` (`3.042`), `speed_lag_1` (`1.137`), `hour_cos` (`0.390`), `speed_change` (`0.220`), `speed_lag_2` (`0.214`) | Same physical ranking, with smaller magnitudes matching smoother Bay Area highway variance. |
| `pems_bay` | `60 min` | `traffic_speed` (`2.609`), `speed_lag_1` (`1.006`), `hour_cos` (`0.990`), `hour_sin` (`0.706`), `day_sin` (`0.363`) | Diurnal and weekly cycles (`day_sin`) become top drivers at `+60m`. |

- **Representative Local Example (`metr_la`, `+15m`, validation sequence):** Base `E[f(x)] = 58.5806 mph` -> Predicted `63.6264 mph` (`additivity_error = 1.00e-5 mph`). Driven upward primarily by `traffic_speed (+2.9261 mph)`, `speed_lag_1 (+1.0116 mph)`, and `hour_sin (+0.4154 mph)`.
- **Visuals:** [traffic_xgboost_global_shap.png](file:///E:/PROJECTS/ROADGUARD-1/reports/explainability/plots/traffic_xgboost_global_shap.png), [traffic_xgboost_shap_beeswarm.png](file:///E:/PROJECTS/ROADGUARD-1/reports/explainability/plots/traffic_xgboost_shap_beeswarm.png), [traffic_xgboost_local_example.png](file:///E:/PROJECTS/ROADGUARD-1/reports/explainability/plots/traffic_xgboost_local_example.png).

### 3.2 Accident Risk Baselines (`logistic_regression` primary vs `random_forest` & `xgboost`)

| Model | Explainer | Top Global Features (`mean(|SHAP|)`) | Critical Audit Observation |
| :--- | :--- | :--- | :--- |
| `logistic_regression` (Primary A27) | `LinearExplainer` (`log_odds`) | `is_low_visibility` (`0.1711`), `Road_Light_Condition_Daylight` (`0.1361`), `Number_of_Vehicles` (`0.1175`), `is_adverse_road_condition` (`0.1037`), `Weather_Clear` (`0.0952`) | Regularized linear weights spread attribution across visibility, lighting, vehicle count, and road-condition flags. |
| `random_forest` (Comparator) | `TreeExplainer` (`class_1_score`) | `is_adverse_road_condition` (`0.0130`), `Driver_Age` (`0.0112`), `Driver_Experience` (`0.0097`), `Number_of_Vehicles` (`0.0096`), `driver_age_minus_experience` (`0.0086`) | Tree splits gravitate toward continuous age/experience splits and engineered ratios. |
| `xgboost` (Comparator) | `TreeExplainer` (`log_odds`) | `Driver_Age` (`0.1895`), `Driver_Experience` (`0.1267`), `Number_of_Vehicles` (`0.1116`), `driver_age_minus_experience` (`0.0856`), `is_adverse_road_condition` (`0.0686`) | Boosted trees heavily exploit `Driver_Age` / `Driver_Experience` interactions. |

- **Representative Local Example (`logistic_regression`, `Foggy`/`Highway`/`Night`/`Driver_Alcohol=1`/`No Light`):** Base log-odds `-0.0505` -> Relative Score `0.3638` (`NOT_CALIBRATED`, `additivity_error = 0.0`). Notice that even though `driver_age_minus_experience (+0.2480)`, `driver_license_margin_flag (+0.2333)`, `Driver_Alcohol (+0.1341)`, and `is_low_visibility (+0.1268)` pushed the score upward, compensating negative weights across remaining indicators pulled overall score below `0.5` — an important diagnostic artifact of A24/A27's near-random synthetic-source labels (`ROC-AUC ~ 0.503`).
- **Visuals:** [risk_global_shap.png](file:///E:/PROJECTS/ROADGUARD-1/reports/explainability/plots/risk_global_shap.png), [risk_logreg_shap_beeswarm.png](file:///E:/PROJECTS/ROADGUARD-1/reports/explainability/plots/risk_logreg_shap_beeswarm.png), [risk_logreg_local_example.png](file:///E:/PROJECTS/ROADGUARD-1/reports/explainability/plots/risk_logreg_local_example.png).

### 3.3 Traffic Anomaly Detection (`IsolationForest`, mean tree isolation path depth)

- **Global Train Background (`n=400`):** Top global mean(`|SHAP|`) features are `is_weekend` (`0.4931` / `0.4974` tree edges), `rolling_std_z` (`0.4295` / `0.3804`), and `is_rush_hour` (`0.3497` / `0.3639`). Why? On typical normal traffic points, sparse regime indicators strongly shift average isolation path depth across trees.
- **Local DisruptionContrast (`metr_la` validation peak disruption, `POSSIBLE_TRAFFIC_DISRUPTION`, score `0.7284`):** Base expected tree depth `11.95` edges drops sharply to `4.68` edges, driven almost entirely by `-1.7615` (`conditional_hour_zscore_z`), `-1.6092` (`traffic_speed_z`), `-1.3064` (`clean_speed_change_z`), and `-1.3014` (`prev_speed_change_z`). This illustrates why **global background importance must never substitute for local event-level explanations**.
- **Visuals:** [anomaly_isoforest_global_shap.png](file:///E:/PROJECTS/ROADGUARD-1/reports/explainability/plots/anomaly_isoforest_global_shap.png), [anomaly_isoforest_local_example.png](file:///E:/PROJECTS/ROADGUARD-1/reports/explainability/plots/anomaly_isoforest_local_example.png).

---

## 4. Methodological Limitations & Interpretation Guardrails

1. **No Causal Claims (`NON_CAUSAL_DISCLAIMER`):** Every SHAP attribution measures marginal statistical contribution to the trained model's numeric output relative to its training background distribution — never real-world traffic physics or crash causation.
2. **Correlated Engineered Features:** Traffic lag terms (`traffic_speed`, `speed_lag_1`, `speed_rolling_mean`) and Accident Risk age/experience (`Driver_Age`, `Driver_Experience`, `driver_age_minus_experience`) are strongly correlated; Shapley credits split across collinear features rather than isolating an independent effect.
3. **Uncalibrated Accident Risk Output:** `LinearExplainer` operates on exact log-odds of a weakly predictive baseline (`ROC-AUC ~ 0.503` on noisy synthetic-like Kaggle records, zero GPS/road_id coordinates). Attributions must never be read as calibrated probability deltas.
4. **Unlabeled Anomaly Heuristic:** `IsolationForest` `TreeExplainer` explains deviation in average random-partition leaf depth (`tree_depth_edges`). Because `METR-LA` and `PEMS-BAY` carry **zero** labeled crash or incident ground truth, local negative SHAP values mean *"unusual traffic behavior relative to historical baseline"*, never *"confirmed collision"*.
5. **Serving Performance:** `TreeExplainer` and `LinearExplainer` load once per model bundle (`RLock`-guarded cache) and compute single-row local explanations in `< 5 ms` without GPU dependencies or Keras/TensorFlow startup overhead.
