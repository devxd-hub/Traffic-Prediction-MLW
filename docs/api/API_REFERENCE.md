# ROADGUARD Backend API v1 Reference (`C16–C25` & System Endpoints)

- **Base URL / Prefix:** `/api/v1`
- **Interactive OpenAPI Discovery:**
  - Swagger UI: `/api/v1/docs`
  - ReDoc: `/api/v1/redoc`
  - OpenAPI JSON Schema: `/api/v1/openapi.json`
- **Headers:**
  - Request correlation: optional `X-Request-ID` (auto-generated UUID if omitted, echoed on responses alongside `X-API-Version: v1`).
  - Optional Authentication: when `ROADGUARD_API_KEY_HEADER_ENABLED=true`, all endpoints except `/api/v1/health` require `X-API-Key: <ROADGUARD_API_ACCESS_KEY>` (constant-time verified; returns `401 UNAUTHORIZED` otherwise).

---

## Standard Envelopes

### Success Envelope (`APIResponse[T]`)
```json
{
  "success": true,
  "status": "OK",
  "data": { ... },
  "message": "Human-readable summary.",
  "meta": {
    "api_version": "v1",
    "timestamp_utc": "2026-12-08T17:00:00+00:00",
    "request_id": "..."
  }
}
```

### Error Envelope (`ErrorResponse`)
Returned consistently across `400`, `401`, `404`, `422`, `500`, and `503`:
```json
{
  "success": false,
  "status": "ERROR",
  "error": {
    "code": "SERVICE_UNAVAILABLE | VALIDATION_ERROR | UNAUTHORIZED | NOT_FOUND | ...",
    "message": "Actionable diagnostic description.",
    "status_code": 422,
    "details": []
  },
  "meta": {
    "api_version": "v1",
    "timestamp_utc": "2026-12-08T17:00:00+00:00",
    "request_id": "..."
  }
}
```

---

## System & Foundation (`C1–C4`)

| Task | Method & Route | Description |
|---|---|---|
| C1/C3 | `GET /api/v1/health` | Runtime readiness & component inspection (ML artifacts, vector store, DB, LLM key presence — no secret leakage) |
| C2/C3 | `GET /api/v1/system/info` | Redacted public config snapshot and discovered `/api/v1/...` route list |
| C4 | `POST /api/v1/system/validate` | Diagnostic payload normalization check for `SafeIdentifier`, `UTCTimestamp`, and `FiniteFloat` |

---

## Traffic APIs (`C16–C17`)

### C16 — `POST /api/v1/traffic/forecast`
Runs Group A short-term traffic speed forecasting (`TrafficForecastEngine`, XGBoost primary). Rejects blocked spatial-graph models (`graph_wavenet`, `dcrnn`, `stgcn`) with `503 SERVICE_UNAVAILABLE`.

- **Request Body (`TrafficForecastRequest`):**
  - `dataset_id`: `"metr_la" | "pems_bay"` (default `"metr_la"`)
  - `model`: `SafeIdentifier` (default `"xgboost"`)
  - `horizon_minutes`: `15 | 30 | 60` (default `15`)
  - `sensor_id`: optional `SafeIdentifier` (`404 NOT_FOUND` if unknown sensor)
  - `test_index`: non-negative integer held-out test index when `historical_observations` omitted
  - `historical_observations`: optional exact 12-step array of `{ "timestamp": UTC, "traffic_speed": float | null }`
  - `persist`: `bool` (default `false`; persists to C14 `predictions` table when `true`)
- **Example Request:**
```json
{
  "dataset_id": "metr_la",
  "model": "xgboost",
  "horizon_minutes": 15,
  "sensor_id": "773869",
  "test_index": 0,
  "persist": false
}
```
- **Example Response Data (`TrafficForecastData`):**
```json
{
  "prediction_id": "uuid",
  "dataset_id": "metr_la",
  "sensor_id": "773869",
  "road_id": null,
  "model_name": "xgboost",
  "model_version": "A19.metr_la.15m",
  "forecast_horizon_minutes": 15,
  "predicted_value": 64.12,
  "target_unit": "mph",
  "prediction_timestamp": "2026-12-08T17:00:00+00:00",
  "prediction_status": "OK",
  "persisted": false
}
```

### C17 — `GET /api/v1/traffic/history`
Queries persisted traffic speed observations (`backend.app.services.traffic.query_traffic_observations`).
- **Query Params (`TrafficHistoryQuery`):** `dataset_id`, `sensor_id`, `road_id`, `start_utc`, `end_utc` (`start_utc <= end_utc`), `limit` (`1..500`).
- **Status Codes:** `200 OK` (with `count: 0` if no rows match), `422` invalid params/time window, `503` if DB unavailable/unmigrated.

---

## Risk, Hotspots, Explainability & Anomalies (`C18–C21`)

### C18 — `POST /api/v1/risk/predict`
Runs Group A scenario-based accident-risk inference (`NOT_CALIBRATED`, always tagged `is_hypothetical: true`).

- **Required 12 Schema Fields (`AccidentRiskFeatureInput`):**
  `Weather`, `Road_Type`, `Time_of_Day`, `Traffic_Density` (`0..10`), `Speed_Limit` (`5..200`), `Number_of_Vehicles` (`0..200`), `Driver_Alcohol` (`0..1`), `Road_Condition`, `Vehicle_Type`, `Driver_Age` (`16..100`), `Driver_Experience` (`0..85`), `Road_Light_Condition` (`"Artificial Light" | "Daylight" | "No Light"`), plus `model_id` (`"logistic_regression" | "random_forest" | "xgboost"`), `allow_missing_feature_values`, `persist`.

### C19 — `GET /api/v1/risk/hotspots`
Returns map-ready WGS84 (`SRID 4326`) road segments strictly separating **predicted model risk** (`predicted_risk`) from **historical accident records** (`historical_accident_summary` / `nearby_recorded_accidents`).
- **Query Modes (`RiskHotspotsQuery`):**
  - Bounding box: `min_lat`, `min_lon`, `max_lat`, `max_lon` (`min <= max`, WGS84 bounds)
  - Radius search: `latitude`, `longitude`, `radius_m` (`0 < radius_m <= 50000`)
  - Optional: `highway_class`, `include_city_aggregates` (`bool`), `limit` (`1..200`)

### C20 — `POST /api/v1/risk/explain`
Runs `RoadguardExplainer.explain_risk_local` + `standardize_explanation` returning ranked local SHAP attributions alongside the prediction, explicitly flagged `is_causal: false`. Supports `persist: true` (C14 + C15 relational save).

### C21 — `POST /api/v1/anomalies/detect` & `GET /api/v1/anomalies/events`
- `POST /api/v1/anomalies/detect`: Runs Group A unsupervised IsolationForest anomaly detection + TreeSHAP explanation over held-out split slices (`test_index`), custom observation windows (`observations`, min 3 steps), or raw 8-feature vectors (`feature_vector`). Enforces `is_confirmed_incident: false` and marks zero/missing speed telemetry as `SENSOR_OUTAGE_EXCLUDED` (`anomaly_score: null`).
- `GET /api/v1/anomalies/events`: Filters persisted events by `dataset_id`, `sensor_id`, `road_id`, `detection_status`, `start_utc`, `end_utc`, `limit`.

---

## AI & Knowledge (`C22–C23`)

### C22 — `POST /api/v1/knowledge/search`
Executes Group B Hybrid RRF RAG search (`Qdrant` dense ONNX embeddings + BM25 lexical fusion + chunk context selection + citation metadata extraction).
- **Body (`KnowledgeSearchRequest`):** `query` (`2..1000` chars), `top_k` (`1..10`), optional `category` (`"mv_act" | "nhai" | "who" | "research" | "ml_docs"`).

### C23 — `POST /api/v1/ai/chat`
Multi-turn orchestration entrypoint (`RoadguardOrchestrator`) connecting B28 intent classification, B25–B27 tools, B29 compartmented context aggregation, B31 citation & response validation, and B32 session memory.
- **Body (`AIChatRequest`):** `message`, optional `session_id`, optional structured domain hints (`traffic_input`, `risk_input`, `anomaly_input`, `scenario_input`, `identifiers`, `location_name`, `test_index`, `expect_json`, `generate_report`).
- **Behavior on Provider Outage:** Missing LLM credentials or upstream provider errors return `503 SERVICE_UNAVAILABLE` (`ErrorResponse`) without exposing credentials.

---

## Scenario & Reporting (`C24–C25`)

### C24 — `POST /api/v1/scenarios/simulate`
Executes Group B `B33–B37` counterfactual scenario comparison over non-mutated baseline inputs, returning `is_hypothetical: true`, `feature_changes`, baseline vs. scenario predictions, deltas, optional SHAP explanations, and RAG citations.
- **Supported Scenarios:**
  - `increased_rainfall` (`accident_risk` only; rejected `422` on `traffic_forecasting`)
  - `increased_traffic_volume` (`accident_risk` only)
  - `reduced_road_speed` (`accident_risk` and `traffic_forecasting`)
  - `temporary_road_disruption` (`accident_risk` and `traffic_forecasting`)

### C25 — `POST /api/v1/reports/generate`
Generates structured multi-domain reports across `traffic_forecasting`, `accident_risk`, `anomaly_detection`, `scenario_comparison`, and `general_road_safety`, running `validate_generated_report` for schema and citation traceability. Returns JSON (`report`), optional Markdown (`markdown`), and `validation` details (enforces `422` when `strict_validation: true` and validation fails).

---

## Known System Limitations Reflected by APIs
1. **Ungeocoded Traffic Sensors (`0/532`):** METR-LA and PEMS-BAY sensors carry `road_id: null` and zero GPS coordinates; spatial graph forecasters (`graph_wavenet`, `dcrnn`, `stgcn`) return `503 SERVICE_UNAVAILABLE`.
2. **No Operational Meteorological Feed:** Live/historical weather storage returns `UNAVAILABLE`; `weather_observations` strictly blocks synthetic Kaggle weather categories.
3. **Uncalibrated Scenario Risk & Unlabeled Anomalies:** Accident-risk scores carry `calibration_status: "NOT_CALIBRATED"` and `is_hypothetical: true`; anomaly events strictly enforce `is_confirmed_incident: false`.
4. **LLM Credentials:** Live `/api/v1/ai/chat` synthesis requires `GEMINI_API_KEY` or `GOOGLE_API_KEY` (returns `503` otherwise; mocked in deterministic tests).
