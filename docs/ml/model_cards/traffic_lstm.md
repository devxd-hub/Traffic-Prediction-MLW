# Model Card — Multi-Horizon Sequential LSTM Traffic Forecaster

## A. Model Identity
- **Model Name:** `LSTM (Multi-Horizon)`
- **Model Family:** `traffic_forecasting`
- **Model Version:** `keras-lstm-metr_la-a20` and `keras-lstm-pems_bay-a20`
- **Experiment / Run Identifiers:** `A20` runs under `roadguard/traffic_forecasting/lstm` (`29b75021...`, `c20edc34...`); Artifact Bundles `traffic_forecasting/lstm/{metr_la,pems_bay}/keras-lstm-{metr_la,pems_bay}-a20`
- **Current Status:** **Evaluated — Secondary Comparator (Not Selected as Primary Inference Engine)**

## B. Purpose
- **What it does:** Jointly predicts `[15min, 30min, 60min]` future sensor speeds from a 60-minute `(12, 11)` temporal window per sensor.
- **Intended Users & Use Cases:** Deep-learning benchmark comparator against tabular `XGBoost` and potential future `30–60 min` MAE research.

## C. Training Data
- **Datasets & Sources:** `metr_la` (`METR-LA`, `207` sensors) and `pems_bay` (`PEMS-BAY`, `325` sensors), chronological `70/10/20` splits (`A17`)
- **Time Period:** Same splits as `traffic_xgboost` (`2012-03`–`06` and `2017-01`–`06`)
- **Target Variable:** `traffic_speed` (`mph`) across `[15m, 30m, 60m]`
- **Important Features (`11` sequential inputs):** `traffic_speed_scaled`, `speed_change_scaled`, `speed_rolling_std_scaled`, `sensor_baseline_scaled`, `hour_sin`, `hour_cos`, `day_sin`, `day_cos`, `is_weekend`, `is_rush_hour`, `is_zero_dropout`

## D. Methodology
- **Architecture:** `Input(12, 11) -> LSTM(64, return_sequences=True) -> Dropout(0.15) -> LSTM(32) -> Dropout(0.15) -> Dense(32, relu) -> Dense(3, linear)`
- **Training Configuration:** TensorFlow/Keras CPU, `Adam(lr=0.001)`, custom `masked_mae_loss` ignoring `0.0`/NaN targets, `batch_size=512`, `epochs=12`, `EarlyStopping(patience=3)`, `random_state=42`, strided `150,000` train / `50,000` val sequences (METR-LA stopped at best epoch `7`, PEMS-BAY best epoch `12`)
- **Preprocessing:** Per-sensor forward-fill on `0.0` dropouts + train-only scaling (`scaling_parameters.json`)

## E. Evaluation (`y_true > 0.0` mph, Aligned Test Origins `[val_end + 11 .. T)`)
- **METR-LA (`15m` / `30m` / `60m`):** MAE `3.2233` / **`3.6970`** / **`4.6028`** mph; RMSE `6.0242` / `7.1623` / `8.9146` mph
- **PEMS-BAY (`15m` / `30m` / `60m`):** MAE `1.5719` / **`1.9172`** / `2.5842` mph; RMSE `3.1970` / `4.2375` / `5.8759` mph
- **Comparison (`A22`):** Wins **3/6** MAE comparisons (`METR-LA 30m/60m`, `PEMS-BAY 30m`), loses **6/6** RMSE comparisons to `XGBoost`, and runs ~`35.8x` slower on CPU (`28.35s` avg test infer).

## F. Artifacts
- **Model Files (`0.84 MB` total):** `models/traffic/lstm/{metr_la,pems_bay}/lstm_multihorizon.keras`
- **Supporting Files:** `scaling_parameters.json`, `feature_order.json`, `model_config.json`, `training_metadata.json`, `evaluation_metrics.json`
- **Inference Module:** Research helper `predict_lstm_on_grid()` in `backend/app/ml/traffic/lstm_model.py` (not exposed in production A23 `TrafficForecastEngine`).

## G. Explainability
- **Supported Method:** **Excluded (`UnsupportedModelError` in A33)** — recurrent `(12, 11)` attributions via Gradient/KernelSHAP are noisy, slow, and TensorFlow/`KERAS_HOME`-coupled.

## H. Limitations
- Requires TensorFlow `KERAS_HOME` sandbox workaround; `~35.8x` higher CPU inference cost than XGBoost.
- Higher tail-error RMSE across all 6 evaluations; forward-filled sequences can smooth prolonged dropouts.
- No road-graph topology (`0/532` GPS coords).

## I. Intended Use
- **Appropriate:** Offline research baseline / comparative benchmark.
- **Unsupported:** Production API serving (`TrafficForecastEngine` uses `XGBoost`), real-time explainability UI.
- **Maintenance:** Frozen `A20` comparator.
