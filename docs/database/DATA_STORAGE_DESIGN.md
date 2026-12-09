# ROADGUARD — Milestone C.3 Data Storage & Service Design (`C11–C15`)

## 1. Purpose & Architectural Scope

Milestone C.3 (`C11–C15`) establishes the structured data persistence and service layer on top of the **Milestone C.2** PostgreSQL/PostGIS schema (`backend/app/models/`, `backend/app/database/`, Alembic migrations) while preserving full fidelity with **Group A** ML schemas and **Group B** AI / RAG / Tool rules:

- **Single source of truth for DB logic:** All SQLAlchemy queries, integrity validation, upsert/dedup behavior, and domain-specific guardrails reside exclusively in `backend/app/services/`. FastAPI routes and Group B tools remain decoupled from raw ORM sessions.
- **No fabricated or synthetic operational data:** Real gaps identified across Group A/B (`0/532` geocoded traffic sensors, unavailable external meteorological feed, statistical anomaly detection lacking crash labels) are modeled as explicit nullable columns, validation rejections, or `UNAVAILABLE` responses rather than silent defaults.

---

## 2. Schema Evolution (`20261208_0002_storage_provenance_and_uniques`)

Migration `20261208_0002` builds cleanly on `20261208_0001_initial_roadguard_schema` using SQLAlchemy `batch_alter_table` for both **PostgreSQL 18 + PostGIS** and isolated **SQLite** automated tests:

| Table | Additions / Constraints in `20261208_0002` | Rationale |
|---|---|---|
| `traffic_observations` | `measurement_unit`, `source_name`, `metadata_json`; unique constraint `uq_traffic_obs_dataset_sensor_ts (dataset_id, sensor_id, observed_at_utc)` | Explicit units (`mph`), source provenance, idempotent ingestion |
| `weather_observations` | `metadata_json`; unique constraint `uq_weather_obs_source_loc_ts (source_provider, location_name, observed_at_utc)` | External weather deduplication & provenance |
| `accident_records` | `attributes_json` | Retains full MoRTH 2024 CSV city profile attributes alongside core metrics |
| `predictions` | `target_name`, `predicted_class`, `decision_threshold`, `prediction_status`, `output_metadata_json`; index `ix_predictions_domain_ts (domain, prediction_timestamp_utc)` | Lossless storage for both Group A `TrafficForecastPrediction` and `AccidentRiskPrediction` |
| `anomaly_events` | `anomaly_score` (`nullable=True`), `schema_version`, `event_category`, `metadata_json`; index `ix_anomaly_sensor_ts (sensor_id, event_timestamp_utc)` | Supports `SENSOR_OUTAGE_EXCLUDED` (`anomaly_score=None`) cleanly |
| `explanations` | `domain`, `explanation_type`, `model_name`, `model_version`, `road_id`, `sensor_id`, `metadata_json` | Maps directly from Group A `StandardizedExplanation.to_dict()` |

Shared validation helpers live in `backend/app/services/_storage_utils.py`:
- `StorageValidationError(ValueError)`
- `normalize_utc_dt` (requires/normalizes timezone-aware UTC timestamps)
- `finite_float_or_none` (rejects `NaN`/`inf` and optional negative lower bounds)
- `validate_optional_coords` (delegates to strict WGS84 bounds in `backend/app/services/geo/spatial.py`)
- `verify_optional_road_exists` (verifies `road_segments.road_id` FK before flush when non-null)

---

## 3. Domain Service Modules (`C11–C15`)

### C11 — Traffic Observation Storage (`backend/app/services/traffic/`)
- **Contract:** `TrafficObservationInput`, `save_traffic_observations(...)`, `query_traffic_observations(...)`.
- **Honesty & Provenance:** Retains `road_id=None` when sensors lack verified road mapping (`0/532` in METR-LA / PEMS-BAY), preserves `measurement_unit` (`mph`) and `source_name`, validates finite non-negative speed, verifies `road_id` FK if present, and supports `on_duplicate` modes (`"skip"`, `"update"`, `"error"`).
- **Historical Queries:** Indexed filters over `(dataset_id, sensor_id, observed_at_utc)` and `(road_id, observed_at_utc)` with `[start_utc, end_utc]` bounds.

### C12 — Weather Data Storage (`backend/app/services/weather/`)
- **Contract:** `WeatherObservationInput`, `save_weather_observation(...)`, `query_weather_observations(...)`, `get_weather_coverage_status(...)`.
- **Anti-Fabrication Policy:**
  - Rejects `is_synthetic=True` or providers containing `"synthetic"` / `"kaggle"` (`StorageValidationError`), preventing Kaggle scenario training data from contaminating operational weather records.
  - When zero verified external meteorological rows exist, `query_weather_observations` and `get_weather_coverage_status` explicitly return `status="UNAVAILABLE"` with `external_feed_configured=False` instead of empty success or fabricated defaults.

### C13 — Accident Record Storage (`backend/app/services/accidents/`)
- **Contract:** `AccidentRecordInput`, `save_accident_records(...)`, `ingest_morth_city_risk_csv(...)`, `query_accident_records(...)`.
- **Real Dataset Alignment:** Directly ingests `datasets/processed/accident_risk/indian_city_annual_risk_profile.csv` (50 Indian cities, MoRTH 2024 annual statistics) idempotently with `road_id=None` and full CSV attributes serialized in `attributes_json`. Also supports geocoded road-linked accident records with strict `road_id` FK and WGS84 coordinate checks.

### C14 — Prediction Storage (`backend/app/services/predictions/`)
- **Contract:** `ensure_model_version(...)`, `save_traffic_forecast_prediction(...)`, `save_accident_risk_prediction(...)`, `query_predictions(...)`, `get_prediction_with_explanations(...)`.
- **Group A Schema Fidelity:**
  - Persists `TrafficForecastPrediction.to_dict()` (`domain="traffic_forecasting"`, `target_unit="mph"`, `horizon_minutes`, `forecast_timestamp_utc`, `prediction_status`, `road_id=None` preserved).
  - Persists `AccidentRiskPrediction.to_dict()` (`domain="accident_risk"`, `predicted_class`, `relative_risk_score`, `decision_threshold`, `risk_category`, `calibration_status="NOT_CALIBRATED"`, `is_hypothetical=True` by default for scenario-based risk scoring).
  - Separates observed forecasts from hypothetical scenarios via `include_hypothetical`.

### C15 — Anomaly & Explanation Storage (`backend/app/services/anomalies/`, `backend/app/services/explanations/`)
- **Anomaly Storage (`anomalies`):**
  - Persists Group A `AnomalyEvent.to_dict()` (`schema_version="A32.1.0"`).
  - Enforces `is_confirmed_incident = False` and raises `StorageValidationError` if any payload attempts `detection_status="CONFIRMED_INCIDENT"` or `event_category="CONFIRMED_INCIDENT"`.
  - Allows `anomaly_score=None` exclusively when `detection_status="SENSOR_OUTAGE_EXCLUDED"` (matching Group A A32 outage exclusion rules).
- **Explanation Storage (`explanations`):**
  - Persists Group A `StandardizedExplanation.to_dict()` (mapping `task_domain` -> `domain`, `explanation_scope` -> `explanation_type`, `entity_identifier` -> `sensor_id`, `feature_contributions`, `warnings_and_limitations`).
  - Forces `is_causal = False` and enforces relational linkage requiring at least one verified `prediction_id` or `anomaly_event_id`.
