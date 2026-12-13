# ROADGUARD Harmonized Traffic Dataset Summary

## Dataset Size & Shape

- **Primary Parquet File:** `C:\Users\ABHINAB\OneDrive\Desktop\mlw projct\Traffic-Prediction-MLW\datasets\processed\harmonized\traffic_harmonized.parquet` (391,394,459 bytes / 373.26 MB)
- **Portable CSV File:** `C:\Users\ABHINAB\OneDrive\Desktop\mlw projct\Traffic-Prediction-MLW\datasets\processed\harmonized\traffic_harmonized.csv` (4,827,128,501 bytes / 4603.51 MB)
- **Total Row Count:** 24,032,004
- **Total Column Count:** 31
- **Total Datasets:** 2
- **Total Unique Sensors:** 532
- **Records Removed:** 0
- **Records Imputed:** 0

## Dataset-Wise Contribution

| Dataset | Rows | Sensors | Timestamps | Time Range | Sampling Resolution | Zero Readings |
|---|---:|---:|---:|---|---|---:|
| METR-LA (`metr_la`) | 7,094,304 | 207 | 34,272 | 2012-03-01 00:00:00 to 2012-06-27 23:55:00 | 300s (5min) | 575,302 (8.1094%) |
| PEMS-BAY (`pems_bay`) | 16,937,700 | 325 | 52,116 | 2017-01-01 00:00:00 to 2017-06-30 23:55:00 | 300s (5min) | 521 (0.0031%) |

## Attribute Inventory

| Attribute | Data Type | Description | Unit | Missing % | Source |
|---|---|---|---|---:|---|
| `dataset_id` | `string` | Canonical lowercase dataset key | categorical | 0.0000% | Engineered (Identity) |
| `source_dataset` | `string` | Original dataset name (METR-LA / PEMS-BAY) | categorical | 0.0000% | Source Metadata |
| `source_file` | `string` | Original raw CSV filename | categorical | 0.0000% | Source Metadata |
| `sensor_id` | `string` | Original traffic sensor identifier | identifier | 0.0000% | Raw Column Header |
| `sensor_index` | `int32` | 0-based deterministic column order index within source dataset | index | 0.0000% | Source Column Order |
| `road_id` | `string` | Nullable placeholder for future A14/A15 road-segment ID | identifier | 100.0000% | Graph Interface (Null) |
| `graph_edge_id` | `string` | Nullable placeholder for future A14/A15 graph edge ID | identifier | 100.0000% | Graph Interface (Null) |
| `timestamp` | `timestamp[ns]` | Observation timestamp preserved in source local wall time | datetime | 0.0000% | Raw Timestamp Column |
| `sampling_interval_sec` | `int32` | Nominal dataset sampling interval in seconds (300 = 5 min) | seconds | 0.0000% | Derived Metadata |
| `hour` | `int8` | Hour of day [0, 23] | hours | 0.0000% | Engineered (Temporal) |
| `day_of_week` | `int8` | Day of week [0=Monday, 6=Sunday] | days | 0.0000% | Engineered (Temporal) |
| `day_of_month` | `int8` | Day of month [1, 31] | days | 0.0000% | Engineered (Temporal) |
| `month` | `int8` | Month of year [1, 12] | months | 0.0000% | Engineered (Temporal) |
| `is_weekend` | `int8` | Weekend binary flag (1 for Saturday/Sunday, else 0) | binary | 0.0000% | Engineered (Temporal) |
| `is_rush_hour` | `int8` | Commute peak flag (hours 7-10 or 16-19) | binary | 0.0000% | Engineered (Temporal) |
| `traffic_speed` | `float32` | Observed highway traffic speed (0.0 denotes detector dropout/zero) | mph | 0.0000% | Raw Sensor Measurement |
| `speed_unit` | `string` | Unit of traffic_speed measurement | unit | 0.0000% | Source Documentation |
| `hour_sin` | `float32` | Sine cyclical encoding of hour (period=24) | unitless [-1, 1] | 0.0000% | Engineered (Cyclical) |
| `hour_cos` | `float32` | Cosine cyclical encoding of hour (period=24) | unitless [-1, 1] | 0.0000% | Engineered (Cyclical) |
| `day_sin` | `float32` | Sine cyclical encoding of day_of_week (period=7) | unitless [-1, 1] | 0.0000% | Engineered (Cyclical) |
| `day_cos` | `float32` | Cosine cyclical encoding of day_of_week (period=7) | unitless [-1, 1] | 0.0000% | Engineered (Cyclical) |
| `speed_lag_1` | `float32` | Previous 1-step (t - 1) traffic speed within same dataset & sensor | mph | 0.0022% | Engineered (Lag) |
| `speed_lag_2` | `float32` | Previous 2-step (t - 2) traffic speed within same dataset & sensor | mph | 0.0044% | Engineered (Lag) |
| `speed_rolling_mean` | `float32` | Strict past 12-step (1-hour) rolling mean over [t-12, t-1] | mph | 0.0022% | Engineered (Rolling) |
| `speed_rolling_std` | `float32` | Strict past 12-step (1-hour) rolling std over [t-12, t-1] | mph | 0.0044% | Engineered (Rolling) |
| `speed_change` | `float32` | 1-step backward speed difference: speed[t] - speed[t-1] | mph | 0.0022% | Engineered (Delta) |
| `speed_pct_change` | `float32` | 1-step backward relative change when speed[t-1] > 0 | ratio | 2.3983% | Engineered (Delta) |
| `is_missing` | `bool` | True when traffic_speed is NaN | boolean | 0.0000% | Engineered (Quality) |
| `is_imputed` | `bool` | True when traffic_speed was imputed (always False here) | boolean | 0.0000% | Engineered (Quality) |
| `is_valid` | `bool` | True when traffic_speed is finite and within [0.0, 120.0] mph | boolean | 0.0000% | Engineered (Quality) |
| `quality_flag` | `string` | Row quality classification (OK, ZERO_READING, MISSING, OUT_OF_RANGE) | categorical | 0.0000% | Engineered (Quality) |
