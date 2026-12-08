# ROADGUARD A23 — Traffic Forecast Inference Module Documentation

## 1. Selected Model & Architecture
- **Selected Primary Model (from A22):** `XGBoost` (`xgboost.XGBRegressor`), independent per dataset (`metr_la`, `pems_bay`) and per forecast horizon (`15min`, `30min`, `60min`).
- **Implementation Module:** `backend/app/ml/traffic/inference.py` (`TrafficForecastEngine`, `ForecastRequest`, `ForecastPrediction`, `HistoricalObservation`, `load_inference_engine`, `predict_traffic_speed`, `predict_traffic_speed_batch`).
- **Framework Independence:** Pure Python + NumPy + Pandas + XGBoost interface. Completely independent of FastAPI and training notebooks; ready for Group C backend service imports.

## 2. Model & Preprocessing Artifact Locations
All artifacts live under `models/traffic/xgboost/<dataset_id>/` (`dataset_id` in `{"metr_la", "pems_bay"}`):
- `xgb_horizon_15min.ubj`, `xgb_horizon_30min.ubj`, `xgb_horizon_60min.ubj` — trained native XGBoost binaries.
- `feature_list.json` — canonical ordered 17-feature contract (`XGBOOST_FEATURE_NAMES`).
- `preprocessing_metadata.json` — train-only Z-score `scaler_params` (`mean`, `std`), `zero_is_missing` flag, and dataset verification metadata.
- `model_config.json` — XGBoost hyperparameter configuration.
- `training_metadata.json` — `xgboost_version`, random seed, sample counts, and version identification.
- `datasets/processed/harmonized/sensor_metadata_inventory.csv` — verified `sensor_id` $\to$ `sensor_index` registry (`207` METR-LA sensors, `325` PEMS-BAY sensors; `road_id` column is currently empty/`None`).

## 3. Supported Datasets & Horizons
- **Datasets (strictly independent):**
  - `metr_la` (`METR-LA`, 207 sensors, 5-minute interval, `mph`).
  - `pems_bay` (`PEMS-BAY`, 325 sensors, 5-minute interval, `mph`).
- **Forecast Horizons:** `15`, `30`, `60` minutes (`3`, `6`, `12` steps at 5-minute sampling).

## 4. Input Contract (`ForecastRequest`)
```python
@dataclass(frozen=True)
class HistoricalObservation:
    timestamp: str | datetime | pd.Timestamp
    traffic_speed: float  # finite, in [0.0, 120.0]

@dataclass(frozen=True)
class ForecastRequest:
    dataset_id: str
    sensor_id: str
    forecast_horizon_minutes: int  # 15, 30, or 60
    timestamp: str | datetime | pd.Timestamp | None = None
    historical_observations: Sequence[HistoricalObservation | Mapping[str, Any]] | None = None
    engineered_features: Mapping[str, float] | None = None
    engineered_feature_order: Sequence[str] | None = None
    features_are_scaled: bool = False
    sensor_index: int | None = None
    road_id: str | None = None  # rejected unless verified sensor-to-road mapping exists
```
### Validation Rules
- `dataset_id` and `sensor_id` must be non-empty; `sensor_id` is validated against the dataset's registered sensor table.
- `forecast_horizon_minutes` must be an exact supported integer (`15`, `30`, `60`; booleans rejected).
- `historical_observations` must contain **at least 12 contiguous observations** spaced strictly at 5-minute intervals, ending at `timestamp`, with no `NaN`/`None`/negative/out-of-range (`> 120.0`) values and **zero future observations** (`obs.timestamp > timestamp`). Missing timestamps or `NaN` speeds raise `ForecastValidationError` instead of inventing observations.
- When `engineered_features` is passed directly, exact 17-feature ordering (`engineered_feature_order` or dict key insertion order matching `feature_list.json`) is enforced.

## 5. Output Contract (`ForecastPrediction`)
- `prediction_id`: UUID4 string.
- `dataset_id`: `"metr_la"` or `"pems_bay"`.
- `sensor_id`: verified sensor identifier.
- `road_id`: `None` (no verified sensor-to-road mapping exists yet; never fabricated).
- `prediction_timestamp`: UTC ISO-8601 execution timestamp.
- `forecast_timestamp`: ISO-8601 target timestamp (`input_timestamp + forecast_horizon_minutes`).
- `forecast_horizon_minutes`: integer horizon (`15`, `30`, `60`).
- `predicted_value`: rounded `float` (`traffic_speed` in `mph`).
- `target_name`: `"traffic_speed"`.
- `target_unit`: `"mph"`.
- `model_name`: `"XGBoost"` (or `"Persistence (Explicit Baseline Fallback)"` only when explicitly enabled).
- `model_version`: e.g. `"xgboost-3.4.1-metr_la-15min"`.
- `input_timestamp`: ISO-8601 origin timestamp.
- `prediction_status`: `"OK"` or `"BASELINE_FALLBACK"`.

## 6. Preprocessing Consistency
- **No Scaler Refitting:** Reuses saved train-only Z-score parameters from `preprocessing_metadata.json`.
- **17 Canonical Features:** `traffic_speed`, `speed_lag_1`, `speed_lag_2`, `speed_lag_3`, `speed_lag_6`, `speed_lag_11`, `speed_rolling_mean`, `speed_rolling_std`, `speed_change`, `hour_sin`, `hour_cos`, `day_sin`, `day_cos`, `is_weekend`, `is_rush_hour`, `origin_is_zero`, `sensor_index`.
- **Missing-Value Parity:** `0.0` loop-detector dropout values in speed/lag features are converted to `np.nan` for XGBoost's native missing-value branching alongside `origin_is_zero = 1.0`. Verified bit-exact parity (`66.6213` mph vs. A19 `predict_on_feature_tensor`) on production `METR-LA` test artifacts.

## 7. Error Handling & Fallback Policy
Controlled exception hierarchy (`ForecastInferenceError`):
- `ArtifactNotFoundError`: missing model `.ubj` binary, directory, or JSON metadata (lists exact missing path).
- `ArtifactCompatibilityError`: corrupt JSON/model file, feature-order mismatch, dataset mismatch, or missing scaler keys.
- `ForecastValidationError`: invalid inputs, missing observations, future leakage, unsupported horizon, unknown sensor, unverified `road_id`, or wrong feature order.
- **No Silent Fallback:** Default `allow_baseline_fallback=False` never guesses or falls back to LSTM/baselines when artifacts are missing. Optional `allow_baseline_fallback=True` falls back strictly to A18 **Persistence** (latest non-zero reading in the window) and sets `prediction_status="BASELINE_FALLBACK"`.

## 8. Group C Backend Integration Example
```python
from backend.app.ml.traffic import (
    ForecastRequest,
    HistoricalObservation,
    load_inference_engine,
)

# Initialize once during backend startup / dependency singleton
engine = load_inference_engine(preload_datasets=("metr_la", "pems_bay"))

observations = [
    HistoricalObservation(timestamp="2012-06-04T05:55:00", traffic_speed=64.0),
    # ... 12+ contiguous 5-min observations up to 2012-06-04T06:50:00
]
prediction = engine.predict(
    ForecastRequest(
        dataset_id="metr_la",
        sensor_id="773869",
        forecast_horizon_minutes=15,
        timestamp="2012-06-04T06:50:00",
        historical_observations=observations,
    )
)
payload = prediction.to_dict()
```

## 9. Observed Performance (Real Artifacts)
- Engine cold preload (`metr_la` + `pems_bay`, 6 `.ubj` models): **`0.2079s`**.
- Single-sensor forecast (`metr_la`, `15min`): **`1.456 ms`**.
- Batched 50-sensor forecast (`pems_bay`, `30min`): **`6.766 ms`** (`0.135 ms/sensor`).

## 10. Limitations
- Predictions are **sensor-level** (`sensor_id`); `road_id` remains `None` until sensor GPS coordinates are supplied and A14–A16 road mapping runs.
- Irregular or missing timestamps in live streams (e.g., sensor offline gaps) fail validation rather than synthesizing interpolated values.
