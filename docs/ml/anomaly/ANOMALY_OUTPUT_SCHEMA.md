# ROADGUARD A32 — Standardized Anomaly Output & Event Representation

**Status:** Completed (Schema Implemented, Validated Against Real A30 Artifacts & Tested)
**Module:** `backend/app/ml/anomaly/events.py`
**Schema Version:** `A32.1.0`
**Primary Detector:** `isolation_forest` (`A30.1.0-isolation_forest`, trained in A30, selected in A31)

---

## 1. Standardized Event Schema (`AnomalyEvent`)

| Field Name | Python / JSON Type | Required / Nullable | Description |
|---|---|---|---|
| `event_id` | `str` | Required (non-empty) | Unique UUID4 event identifier |
| `schema_version` | `str` | Required | Schema version (`"A32.1.0"`) |
| `dataset_id` | `str` | Required (non-empty) | Source network ID (`"metr_la"` or `"pems_bay"`) |
| `road_segment_id` | `Optional[str]` | **Nullable (`None`)** | Physical road ID — strictly `None` unless `verified_road_mapping=True`; never fabricated (`0/532` sensors geocoded) |
| `sensor_id` | `str` | Required (non-empty) | Verified source loop-detector ID preserved without substitution |
| `timestamp` | `str` | Required | Event observation timestamp normalized strictly to **UTC ISO-8601 (`+00:00`)** |
| `emitted_at_utc` | `str` | Required | UTC ISO-8601 timestamp when `AnomalyEvent` was constructed |
| `anomaly_score` | `Optional[float]` | **Nullable (`None` on outage)** | Non-negative statistical deviation score (higher = stronger deviation); **`None` when `SENSOR_OUTAGE_EXCLUDED`** |
| `detection_status` | `str` | Required | One of `NORMAL`, `STATISTICAL_ANOMALY`, `POSSIBLE_TRAFFIC_DISRUPTION`, `SENSOR_OUTAGE_EXCLUDED` |
| `event_category` | `Optional[str]` | **Nullable** | `null` (`NORMAL` / outage), `"STATISTICAL_ANOMALY"`, or `"TRAFFIC_DISRUPTION"`. Automated outputs **never emit `"CONFIRMED_INCIDENT"`** |
| `traffic_observation` | `Dict[str, Any]` | Required | `{"traffic_speed_mph": float\|null, "speed_unit": "mph", "expected_baseline_speed_mph": float\|null, "clean_speed_change_mph": float\|null, "is_sensor_outage": bool}` |
| `model_name` | `str` | Required | Detector identifier (e.g., `"isolation_forest"`) |
| `model_version` | `str` | Required | Stable artifact version (e.g., `"A30.1.0-isolation_forest"`) |
| `detection_threshold` | `float` | Required (`> 0`) | Reproducible `train`-derived threshold stored with model (`0.620345` LA / `0.634456` Bay) |
| `feature_summary` | `Dict[str, float]` | Optional (`{}` on outage) | Key-value dictionary of the 10 `ANOMALY_FEATURE_NAMES` fed into the detector |
| `event_metadata` | `Dict[str, Any]` | Required | Contains `consecutive_anomalous_steps`, `persistence_required_steps`, `threshold_method`, `score_interpretation`, `detection_confidence` (`null`), and `confidence_note` |
| `warnings` | `List[str]` | Required | Non-empty advisories clarifying uncalibrated score semantics, missing `road_segment_id`, outage exclusion, and plateau decay |

---

## 2. Timestamp & Timezone Policy
- `normalize_utc_timestamp()` parses incoming ISO strings, `datetime`, or `pd.Timestamp` values (`NaT`, empty strings, `None`, and `bool` raise `AnomalyEventValidationError`).
- Naive source timestamps (e.g., `"2012-06-17 20:00:00"`) are interpreted as dataset clock time normalized cleanly via UTC ISO-8601 (`+00:00`); timezone-aware timestamps (e.g., `-07:00`) are converted deterministically to `+00:00`.

## 3. Detection Status Meanings & Score Interpretation

| `detection_status` | `event_category` | Trigger Condition | Operational Meaning |
|---|---|---|---|
| `NORMAL` | `null` | `speed > 0` and `anomaly_score < detection_threshold` | Ordinary conditional sensor behavior inside historical `train` p99 envelope. |
| `STATISTICAL_ANOMALY` | `"STATISTICAL_ANOMALY"` | `anomaly_score >= detection_threshold` and `consecutive_steps < 3` | Short or transient unusual statistical deviation; may reflect sudden onset shock or single-step sensor turbulence. |
| `POSSIBLE_TRAFFIC_DISRUPTION` | `"TRAFFIC_DISRUPTION"` | `anomaly_score >= detection_threshold` and `consecutive_steps >= 3` | Sustained anomaly across $\ge 3$ contiguous 5-min steps (`15+` min); indicates likely traffic disruption/congestion shock, **not confirmed incident**. |
| `SENSOR_OUTAGE_EXCLUDED` | `null` | `observed_speed_mph is None` or `<= 0.0` | Telemetry outage excluded before anomaly scoring (`anomaly_score = null`). |
| *(Blocked)* `CONFIRMED_INCIDENT` | — | Never emitted automatically | External crash/closure confirmation is absent in `METR-LA`/`PEMS-BAY`; `AnomalyEvent` explicitly rejects `CONFIRMED_INCIDENT` from automated pipelines. |

---

## 4. Verified Real Example Output (`METR-LA`, `isolation_forest`)

```json
{
  "event_id": "681513d1-d9da-416d-964a-7b126862d20c",
  "schema_version": "A32.1.0",
  "dataset_id": "metr_la",
  "road_segment_id": null,
  "sensor_id": "717489",
  "timestamp": "2012-06-17T20:00:00+00:00",
  "emitted_at_utc": "2026-12-07T16:14:31.882844+00:00",
  "anomaly_score": 0.756625,
  "detection_status": "POSSIBLE_TRAFFIC_DISRUPTION",
  "event_category": "TRAFFIC_DISRUPTION",
  "traffic_observation": {
    "traffic_speed_mph": 14.25,
    "speed_unit": "mph",
    "expected_baseline_speed_mph": null,
    "clean_speed_change_mph": -22.19,
    "is_sensor_outage": false
  },
  "model_name": "isolation_forest",
  "model_version": "A30.1.0-isolation_forest",
  "detection_threshold": 0.620345,
  "feature_summary": {
    "traffic_speed_z": -3.457433,
    "clean_speed_change_z": -5.041905,
    "local_rolling_zscore_z": -0.202848,
    "conditional_hour_zscore_z": -10.745819,
    "rolling_std_z": 4.913015,
    "prev_speed_change_z": -5.740178,
    "hour_sin": -0.866025,
    "hour_cos": 0.5,
    "is_weekend": 1.0,
    "is_rush_hour": 0.0
  },
  "event_metadata": {
    "consecutive_anomalous_steps": 3,
    "persistence_required_steps": 3,
    "threshold_method": "Train score quantile 0.99",
    "score_interpretation": "Negated sklearn IsolationForest.score_samples (higher = shorter tree path = more anomalous)",
    "detection_confidence": null,
    "confidence_note": "No labeled incident ground truth exists on METR-LA/PEMS-BAY."
  },
  "warnings": [
    "anomaly_score is an uncalibrated unsupervised deviation score (NOT accident probability).",
    "road_segment_id unavailable (0/532 sensors geocoded); retained verified sensor_id only.",
    "Isolation Forest scores may decay on flat depressed-speed plateaus after initial shock onset."
  ]
}
```

---

## 5. Backend, Frontend & Group B Integration Contract
- **HTTP/Route Independence:** `backend/app/ml/anomaly/events.py` (`AnomalyEventService`, `build_anomaly_event`) has zero FastAPI/HTTP imports.
- **For Backend API Endpoints (Group C):** Load `AnomalyEventService("metr_la")` and `AnomalyEventService("pems_bay")` once at startup (`app.state`); serialize returned `AnomalyEvent.to_dict()` payloads; map `AnomalyEventValidationError` $\to$ HTTP `422`.
- **For Frontend Visualizations (`frontend/`):** Plot `timestamp` (UTC ISO-8601), `sensor_id`, `traffic_observation.traffic_speed_mph`, and color-code badges strictly using `detection_status` (`POSSIBLE_TRAFFIC_DISRUPTION` vs `STATISTICAL_ANOMALY` vs `SENSOR_OUTAGE_EXCLUDED`), rendering warnings without displaying `CONFIRMED_INCIDENT` or fake crash probabilities.
- **For Group B AI Reporting & Orchestration:** Combine alongside A23 `ForecastPrediction` and A28 `AccidentRiskPrediction` using explicit schema boundaries (`dataset_id`, `sensor_id`, `event_metadata.confidence_note`).

## 6. Known Limitations
- `road_segment_id` remains `null` until sensor coordinates and A14–A16 road mappings are added.
- `detection_confidence` remains `null` because `METR-LA` and `PEMS-BAY` lack ground-truth incident labels.
- No inference duplication occurs: `AnomalyEventService` calls `load_anomaly_model_bundle` and `score_observations_with_model` directly from A30 `models.py`.
