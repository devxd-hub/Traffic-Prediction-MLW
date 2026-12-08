# ROADGUARD A20 — Sequential LSTM Traffic Forecasting Report

Generated At (UTC): `2026-12-07T10:22:02.079330+00:00`

## 1. Model Architecture & Sequence Design
- **Framework:** TensorFlow / Keras (CPU execution)
- **Multi-Horizon Strategy:** Single multi-output model predicting `[15min, 30min, 60min]` simultaneously.
- **Architecture:** `Input(shape=(12, 11))` -> `LSTM(64, return_sequences=True)` -> `Dropout(0.15)` -> `LSTM(32)` -> `Dropout(0.15)` -> `Dense(32, relu)` -> `Dense(3, linear)`
- **Input Tensor Shape:** `(batch_size, 12, 11)` | **Output Tensor Shape:** `(batch_size, 3)`
- **Input Features (11, strictly `<= t`):** `traffic_speed_scaled`, `speed_change_scaled`, `speed_rolling_std_scaled`, `sensor_baseline_scaled`, `hour_sin`, `hour_cos`, `day_sin`, `day_cos`, `is_weekend`, `is_rush_hour`, `is_zero_dropout`
- **Training Config:** `Adam(lr=0.001)`, `masked_mae_loss` (ignores `0.0`/NaN targets), `batch_size=512`, `epochs=12`, `EarlyStopping(patience=3)`, `random_state=42`
- **Sequence Sampling:** `max_train_sequences=150000`, `max_val_sequences=50000` (deterministic chronological stride; inference evaluated across all valid test origins `[val_end + 11 .. T)`).

## 2. Test Set Performance & Comparison (`y_true > 0.0` mph)

| Dataset | Horizon | LSTM MAE | LSTM RMSE | LSTM MAPE (%) | LSTM sMAPE (%) | Persistence MAE | Hist Mean MAE | XGBoost MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `metr_la` (METR-LA) | 15min | 3.2233 | 6.0242 | 9.1692 | 7.3779 | 3.4925 | 7.5166 | 3.1476 |
| `metr_la` (METR-LA) | 30min | 3.6970 | 7.1623 | 10.7212 | 8.3893 | 4.1952 | 7.5179 | 3.8307 |
| `metr_la` (METR-LA) | 60min | 4.6028 | 8.9146 | 13.6408 | 10.3000 | 5.3631 | 7.5204 | 4.6733 |
| `pems_bay` (PEMS-BAY) | 15min | 1.5719 | 3.1970 | 3.4577 | 3.1663 | 1.5912 | 5.4056 | 1.4554 |
| `pems_bay` (PEMS-BAY) | 30min | 1.9172 | 4.2375 | 4.3473 | 3.8733 | 2.1713 | 5.4059 | 1.9563 |
| `pems_bay` (PEMS-BAY) | 60min | 2.5842 | 5.8759 | 6.0686 | 5.2306 | 3.0398 | 5.4069 | 2.5020 |

## 3. Training & Inference Timing

- **`metr_la` (METR-LA):** epochs=10 (best_epoch=7), train_seqs=150,000, val_seqs=50,000, train_time=79.9684s, val_infer_time=7.2623s, test_infer_time=14.0248s
- **`pems_bay` (PEMS-BAY):** epochs=12 (best_epoch=12), train_seqs=150,000, val_seqs=50,000, train_time=108.9934s, val_infer_time=18.2031s, test_infer_time=35.3095s

## 4. Limitations
- Trained on CPU using deterministic strided training sequences (`150,000` per dataset) rather than every sliding window across 4.9M–11.8M windows.
- Operates on isolated per-sensor sequences without road-graph spatial neighbor aggregation (sensor GPS coordinates are absent in the repository).
- Evaluates test sequences starting at `val_end + 11` (first full 60-minute window strictly inside `test`) to prevent train/val data from entering test input windows.
