# ROADGUARD — Phase 5 ML Backend Integration Audit

**Objective:** Ensure every traffic forecast, accident-risk score, anomaly event, and SHAP explanation exposed via `/api/v1` originates strictly from verified trained Group A inference modules and supplied repository datasets.

---

## 1. Connected Group A Inference Engines & Artifacts

| Domain | Backend Entry Point / Tool | Underlying Group A Module | Artifact Directory & Selection | Input & Preprocessing Contract | Output & Epistemic Guards |
|---|---|---|---|---|---|
| **Traffic Forecasting (`C16`)** | `POST /api/v1/traffic/forecast` & `get_traffic_forecast` | `backend/app/ml/traffic/inference.py::TrafficForecastEngine` | `models/traffic/xgboost/{metr_la,pems_bay}/` (`xgb_horizon_{15,30,60}min.ubj`) | 12 contiguous 5-min speed steps (extracted from `metr_la_test.npz` / `pems_bay_test.npz` via `GET /api/v1/traffic/window` or user sequence) | Predicted speed (`mph`), `model_version`, `forecast_timestamp`, `road_id=null` (`0/532` geocoded). Blocked `graph_wavenet`/`dcrnn`/`stgcn` return `503 SERVICE_UNAVAILABLE`. |
| **Accident Risk (`C18`)** | `POST /api/v1/risk/predict`, `GET /api/v1/risk/samples`, `get_accident_risk` | `backend/app/ml/accident_risk/inference.py::AccidentRiskEngine` | `models/accident_risk/logistic_regression/` (+ `random_forest`, `xgboost` bundles) | Standardized 12 scenario features; genuine test rows exposed cleanly via `GET /api/v1/risk/samples` from `accident_risk_prepared.csv` | Relative propensity score `[0, 1]`, `risk_category` (`LOW`/`MODERATE`/`HIGH`), `calibration_status = NOT_CALIBRATED`, `is_hypothetical = true`. Never represented as calibrated probability. |
| **Anomaly Detection (`C21`)** | `POST /api/v1/anomalies/detect`, `GET /api/v1/anomalies/events` | `backend/app/ml/anomaly/events.py::AnomalyEventService` | `models/anomaly/{metr_la,pems_bay}/isolation_forest/` | 8-feature rolling window extracted from real held-out `metr_la_test.npz` / `pems_bay_test.npz` slices or custom valid windows | `NORMAL`, `STATISTICAL_ANOMALY`, `POSSIBLE_TRAFFIC_DISRUPTION`, or `SENSOR_OUTAGE_EXCLUDED` (`anomaly_score = null`); `is_confirmed_incident = false` enforced at schema & DB constraint levels. |
| **Model Explainability (`C20`, `A33/A36`)** | `POST /api/v1/risk/explain` & anomaly TreeSHAP | `backend/app/explainability/explainer.py::RoadguardExplainer` & `standardize_explanation()` | `TreeExplainer` (XGBoost, Random Forest, IsolationForest) & `LinearExplainer` (Logistic Regression) | Uses exact preprocessed model input matrix for that prediction | Ranked top-5 feature attributions (`contribution_value`, `contribution_direction`, `is_causal = false`). |

---

## 2. Model Availability & Readiness States

[`backend/app/services/system_health.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/services/system_health.py) exposes live model availability in `GET /api/v1/health`:
- **`group_a_ml_artifacts` (`READY` / `DEGRADED` / `UNAVAILABLE`):** Verifies `.ubj` traffic models, `.joblib` risk models, and `.joblib` anomaly estimators exist and reports missing artifacts cleanly.
- **Per-Request Failure Semantics:** Missing artifacts raise `503 SERVICE_UNAVAILABLE`, invalid sensor IDs raise `404 NOT_FOUND`, invalid 12-feature schemas or out-of-range numeric values raise `422 VALIDATION_ERROR`, and blocked `graph_wavenet` requests return explicit `503 SERVICE_UNAVAILABLE` citing A21 (`0/532` sensor coordinates).
