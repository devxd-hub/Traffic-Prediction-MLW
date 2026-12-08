# ROADGUARD Feature Engineering Report

## Engineered Features (Included)
- `hour`, `day_of_week`, `day_of_month`, `month`, `is_weekend`, `is_rush_hour`: derived strictly from `timestamp`.
- `hour_sin`, `hour_cos` (period 24) and `day_sin`, `day_cos` (period 7): circular continuity encoding.
- `speed_lag_1`, `speed_lag_2`: strictly backward `shift(1)` / `shift(2)` within `(dataset_id, sensor_id)` sorted chronologically.
- `speed_rolling_mean`, `speed_rolling_std`: strictly backward 12-step (1-hour) window over `speed_lag_1` (`[t-12 .. t-1]`) preventing current/future leakage.
- `speed_change`, `speed_pct_change`: backward 1-step speed delta and relative delta (`speed_lag_1 > 0`).
- `is_missing`, `is_imputed`, `is_valid`, `quality_flag`: explicit observation quality tracking without silent imputation.

## Rejected Features (Not Supported by Source Data)
- `traffic_volume` and `traffic_flow`: rejected because neither `METR-LA.csv` nor `PEMS-BAY.csv` contains vehicle count or occupancy/flow columns.
- `sensor_latitude` / `sensor_longitude` / `road_id`: kept null/unmapped because raw sensor coordinate metadata is absent in the repository.
