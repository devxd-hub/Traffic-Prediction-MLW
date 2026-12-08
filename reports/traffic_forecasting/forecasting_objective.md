# ROADGUARD A17 — Traffic Forecasting Objective

## 1. Prediction Target & Units
- **Target Variable:** `traffic_speed` (`float32`, unit: `mph`)
- **Excluded Unavailable Targets:** `traffic_volume` and `traffic_flow` are **not** present in `METR-LA.csv` or `PEMS-BAY.csv` and are excluded rather than fabricated.
- **Prediction Unit:** `sensor` — `(dataset_id, sensor_id)` independently per dataset (no cross-dataset sensor merging).

## 2. Temporal Configuration
- **Sampling Frequency:** `5 minutes` (`300s`) for both `metr_la` and `pems_bay` (with 1 DST jump on `2017-03-12` in `pems_bay` handled via exact timestamp lookup).
- **Historical Input Window:** `12` steps (`60 minutes`, `[t - 11 .. t]`).
- **Forecasting Horizons:** `15 min (3 steps), 30 min (6 steps), 60 min (12 steps)`.

## 3. Input Features (Strictly Leakage-Free, `<= t`)
- `traffic_speed`, `hour_sin`, `hour_cos`, `day_sin`, `day_cos`, `is_weekend`, `is_rush_hour`, `speed_lag_1`, `speed_lag_2`, `speed_rolling_mean`, `speed_rolling_std`, `speed_change`

## 4. Missing-Data Policy
- `traffic_speed == 0.0` (loop-detector dropouts) and `NaN` targets are **excluded from evaluation metrics** (`y_true > 0.0`).
- Train-only Z-score scalers mask `0.0` and `NaN` values on speed/lag/rolling features so sensor dropouts do not skew mean/std.
- Persistence baseline carries forward the latest valid positive speed within the 60-minute history window when origin `speed[t] == 0.0`.

## 5. Chronological Split Policy (70% / 10% / 20%)
- Strictly chronological by unique timestamp (no random shuffling, no cross-split overlap).

| Dataset | Sensors | Total Timestamps | Train Period | Validation Period | Test Period |
|---|---:|---:|---|---|---|
| `metr_la` (METR-LA) | 207 | 34,272 | 2012-03-01 00:00:00 to 2012-05-23 07:05:00 (23,990 steps) | 2012-05-23 07:10:00 to 2012-06-04 04:40:00 (3,427 steps) | 2012-06-04 04:45:00 to 2012-06-27 23:55:00 (6,855 steps) |
| `pems_bay` (PEMS-BAY) | 325 | 52,116 | 2017-01-01 00:00:00 to 2017-05-07 17:00:00 (36,481 steps) | 2017-05-07 17:05:00 to 2017-05-25 19:15:00 (5,211 steps) | 2017-05-25 19:20:00 to 2017-06-30 23:55:00 (10,424 steps) |

## 6. Evaluation Metrics
- **MAE** (`mph`): Mean Absolute Error over valid positive targets (`y_true > 0`).
- **RMSE** (`mph`): Root Mean Squared Error over valid positive targets.
- **MAPE** (`%`): Computed strictly on positive targets (`y_true > 0`), avoiding zero division.
- **sMAPE** (`%`): Symmetric Mean Absolute Percentage Error (zero-safe alternative).
