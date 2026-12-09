# ROADGUARD — Cross-Group Shared Integration Contracts

This document specifies exact field-level data contracts across **Group A (ML)**, **Group B (RAG/AI)**, **Group C (DB/API)**, and **Frontend TypeScript**, along with explicit transformations implemented where formats differ (zero silent field discarding).

---

## 1. Stable Road & Sensor Identifiers

| Identifier | Semantics & Provenance | Nullable Policy |
|---|---|---|
| `road_id` | Canonical road segment key (`road_segments.road_id`, max 128 chars, validated `SafeIdentifier`) | **Explicitly `null`** for all `532` METR-LA/PEMS-BAY traffic sensors (`0/532` geocoded) and Kaggle synthetic risk scenarios; never fabricated |
| `sensor_id` | Verified traffic sensor ID (e.g., `'773869'` METR-LA, `'400001'` PEMS-BAY) | Non-null on `traffic_observations`, `traffic_forecasting` predictions, and `anomaly_events` |
| `road_or_geographical_identifier` -> `road_id` | Explicit transformation in `save_accident_risk_prediction()`: resolves `road_id ?? prediction_dict["road_id"] ?? prediction_dict["road_or_geographical_identifier"]` via FK check against `road_segments` | Remains `null` unless mapped to an existing `RoadSegment` |

---

## 2. Timestamp Format & Timezone Convention

- **Standard Convention:** **UTC ISO-8601 string ending in `+00:00`** across all DB query responses, API envelopes (`ResponseMeta.timestamp_utc`), and TypeScript models (`UTCTimestamp`).
- **Explicit Normalization:**
  - **Inbound (`UTCTimestamp`, `normalize_utc_dt`):** Accepts ISO-8601 strings (`Z` or explicit offset) or Python `datetime`; naive timestamps are assigned `timezone.utc`, offset timestamps are converted via `.astimezone(timezone.utc)`.
  - **Outbound (`backend/app/services/_storage_utils.py::iso_utc`):** Because SQLite `DATETIME` drops timezone info on read-back while PostgreSQL preserves it, `iso_utc()` explicitly normalizes ORM `datetime` objects back to `+00:00` ISO strings across all 7 service modules (`traffic`, `weather`, `accidents`, `predictions`, `anomalies`, `explanations`, `auth`).

---

## 3. Geographic Coordinate Convention

- **Single CRS Standard:** **WGS84 (`SRID 4326`)** everywhere:
  - Latitude in `[-90.0, 90.0]`
  - Longitude in `[-180.0, 180.0]`
- **Explicit WKT Transformation (`backend/app/services/geo/spatial.py`):** WKT `LINESTRING (LON LAT, ...)` follows OGC `(X=lon, Y=lat)` order and is unpacked explicitly to `(lat, lon)` tuples via `parse_wgs84_wkt_or_centroid()` for Haversine geodesic meter distance calculations and frontend SVG projection (`Wgs84Map.tsx`).

---

## 4. Prediction, Explanation & Anomaly Contracts

- **Traffic Forecast (`TrafficForecastPrediction` <-> `predictions` <-> `TrafficForecastData`):**
  - `predicted_value` (unit `'mph'`), `forecast_horizon_minutes` (`15 | 30 | 60`), `model_name`, `model_version`, `prediction_timestamp`, `forecast_timestamp`, `prediction_status`.
- **Accident Risk (`AccidentRiskPrediction` <-> `predictions` <-> `RiskPredictionData`):**
  - `relative_risk_score` (`predicted_value`), `predicted_class`, `decision_threshold`, `risk_category`, `calibration_status` (`NOT_CALIBRATED`), `is_hypothetical = true`.
- **Anomaly Event (`AnomalyEvent` <-> `anomaly_events` <-> `AnomalyDetectData`):**
  - `schema_version = "A32.1.0"`, `anomaly_score` (`nullable` strictly when `detection_status = "SENSOR_OUTAGE_EXCLUDED"`), `detection_threshold`, `detection_status`, `is_confirmed_incident = false` (enforced by Python guard + SQL `CHECK`).
- **Explanation (`StandardizedExplanation` <-> `explanations` <-> `RiskExplanationData`):**
  - **Explicit Transformation in `save_explanation` (`backend/app/services/explanations/service.py`):** Maps Group A keys (`task_domain` -> `domain`, `explanation_scope` -> `explanation_type`, `entity_identifier` -> `sensor_id`, `explanation_method` -> `method`) and stores `schema_version`, `dataset_id`, `target_variable`, `contribution_direction_semantics`, `timestamp`, `prediction_output_reference`, `important_features`, and `warnings_and_limitations` losslessly inside `metadata_json` with `is_causal = false`.

---

## 5. Citations & Error Contracts

- **Citation Metadata:** Every `Citation` preserves `citation_number`, `citation_id`, `doc_id`, `chunk_id`, `chunk_key`, `title`, `source`, `page`, `section`, `document_identifier`, `category`, `quoted_excerpt`, `formatted_reference`.
- **Unified API Error Envelope (`ErrorResponse` -> `ApiClientError`):** All `4xx`/`5xx` responses conform to `{ "success": false, "status": "ERROR", "error": { "code", "message", "status_code", "details" }, "meta": { "api_version": "v1", "timestamp_utc", "request_id" } }`.
