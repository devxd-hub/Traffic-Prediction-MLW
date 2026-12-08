# Model Card — XGBoost Traffic Speed Forecaster

## A. Model Identity
- **Model Name:** `XGBoost` (`xgboost.XGBRegressor`)
- **Model Family:** `traffic_forecasting`
- **Model Version:** `xgboost-3.4.1-metr_la` (`15min`/`30min`/`60min`) and `xgboost-3.4.1-pems_bay` (`15min`/`30min`/`60min`)
- **Experiment / Run Identifiers:** `A19` runs under `roadguard/traffic_forecasting/xgboost` (`7d63120f...`, `f4536bbb...`, `0362161e...`, `bff7f997...`, `ceb0c539...`, `4a4de2fd...`) and `A22` selection run `e5d7c9c3...`; Artifact Bundles `traffic_forecasting/xgboost/{metr_la,pems_bay}/xgboost-3.4.1-{metr_la,pems_bay}`
- **Current Status:** **Selected Primary for Production Inference (`A22` / `A23`)**

## B. Purpose
- **What it does:** Predicts horizon-specific loop-detector road speed (`15`, `30`, and `60` minutes ahead) for `METR-LA` and `PEMS-BAY` sensors independently.
- **Intended Users & Use Cases:** Group C FastAPI forecasting endpoints, frontend speed-outlook visualizations, and Group B AI intelligence summaries.

## C. Training Data
- **Datasets & Sources:** `metr_la` (`METR-LA`, `207` LA highway sensors) and `pems_bay` (`PEMS-BAY`, `325` Bay Area sensors), harmonized via `A4–A13` and split in `A17`
- **Time Period:** `METR-LA` train `2012-03-01`–`2012-05-23` / test `2012-06-04`–`2012-06-27`; `PEMS-BAY` train `2017-01-01`–`2017-05-07` / test `2017-05-25`–`2017-06-30`
- **Target Variable:** `traffic_speed` (`mph`, `y_true > 0.0`)
- **Important Features (`17` strictly `<= t`):** `traffic_speed`, `speed_lag_1`, `speed_lag_2`, `speed_lag_3`, `speed_lag_6`, `speed_lag_11`, `speed_rolling_mean`, `speed_rolling_std`, `speed_change`, `hour_sin`, `hour_cos`, `day_sin`, `day_cos`, `is_weekend`, `is_rush_hour`, `origin_is_zero`, `sensor_index`

## D. Methodology
- **Algorithm:** Independent `XGBRegressor` per `(dataset_id, horizon)` (`n_estimators=300`, `max_depth=6`, `learning_rate=0.08`, `subsample=0.85`, `colsample_bytree=0.85`, `min_child_weight=5.0`, `reg_lambda=1.0`, `tree_method="hist"`, `early_stopping_rounds=20`, `random_state=42`, `max_train_samples=2,000,000`)
- **Preprocessing:** Zero-speed dropouts (`0.0 mph`) masked to `NaN` (with `origin_is_zero` indicator); train-only Z-score scaling frozen in `preprocessing_metadata.json`

## E. Evaluation (`y_true > 0.0` mph, Aligned Test Origins `[val_end + 11 .. T)`)
- **METR-LA (`15m` / `30m` / `60m`):** MAE `3.1498` / `3.8336` / `4.6742` mph; RMSE **`5.6969`** / **`6.8822`** / **`8.0669`** mph (beats Persistence MAE `3.4946` / `4.1980` / `5.3649` and achieves 3/3 RMSE wins)
- **PEMS-BAY (`15m` / `30m` / `60m`):** MAE **`1.4552`** / `1.9556` / **`2.5022`** mph; RMSE **`2.9680`** / **`4.1134`** / **`5.1076`** mph (beats Persistence MAE `1.5904` / `2.1701` / `3.0388` and achieves 3/3 RMSE wins)
- **Primary Selection Rationale (`A22`):** **6/6 RMSE wins**, **3/6 MAE wins**, ~`35.8x` faster CPU batch inference than `LSTM` (`0.7908s` avg vs `28.3491s`), zero TensorFlow runtime coupling.
- **Thresholds / Calibration:** Not applicable (continuous regression).

## F. Artifacts
- **Model Files (`7.94 MB` total):** `models/traffic/xgboost/{metr_la,pems_bay}/xgb_horizon_{15,30,60}min.ubj`
- **Preprocessing & Configs:** `preprocessing_metadata.json`, `feature_list.json`, `model_config.json`, `training_metadata.json`, `evaluation_metrics.json`
- **Inference Module:** `backend/app/ml/traffic/inference.py` (`TrafficForecastEngine`, `ForecastRequest`, `ForecastPrediction`) — single latency `1.456 ms`, batch-50 `6.766 ms`

## G. Explainability
- **Supported Method:** `shap.TreeExplainer` (`traffic_xgboost` in `backend/app/explainability/`), emitting standardized `A36.1.0` outputs in `mph` (`additivity_error <= 1e-5 mph`, `4.649 ms` cached latency).
- **Global & Local Drivers:** `traffic_speed` & `speed_lag_1` dominate at `+15m` (`5.176` / `2.028` mph on `METR-LA`), shifting toward `hour_cos` (`1.564`) and `sensor_index` (`1.101`) at `+60m`.
- **Limitations:** Statistical correlation only (non-causal); collinear lag features share Shapley credit.

## H. Limitations
- Per-sensor temporal model with **no graph/spatial neighbor aggregation** (`0/532` GPS coordinates; `road_id` resolves to `None`).
- Sensor weights (`sensor_index`) are dataset-bound (`METR-LA` vs `PEMS-BAY` cannot be cross-applied).
- Point estimates without predictive uncertainty intervals; relies on exact `5-min` historical sampling continuity (`METR-LA` `8.11%` raw dropouts, `PEMS-BAY` `0.003%`).

## I. Intended Use
- **Appropriate:** Short-term highway sensor speed forecasting (`15`/`30`/`60` min) inside `METR-LA` or `PEMS-BAY`.
- **Unsupported:** Forecasting unmapped cities/roads (`road_id` assumed), multi-hour causal traffic simulation, or incident prediction.
- **Maintenance:** Selected primary model (`XGBoost 3.4.1`); integrity-checked via `ArtifactManager`.
