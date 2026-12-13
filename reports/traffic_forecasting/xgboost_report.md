# ROADGUARD A19 — XGBoost Traffic Forecasting Report

Generated At (UTC): `2026-12-13T10:07:27.418074+00:00`

## 1. Model Design & Parameters
- **Model:** `xgboost.XGBRegressor` (trained independently per dataset and forecast horizon)
- **Tree Method:** `hist` | **n_estimators:** `300` | **max_depth:** `6` | **learning_rate:** `0.08`
- **subsample:** `0.85` | **colsample_bytree:** `0.85` | **min_child_weight:** `5.0` | **early_stopping_rounds:** `20` | **random_state:** `42`
- **max_train_samples:** `2000000` (uniform chronological stride over training split when exceeded; evaluation runs on 100% of validation and test observations)
- **Input Features (17, strictly `<= t`):** `traffic_speed`, `speed_lag_1`, `speed_lag_2`, `speed_lag_3`, `speed_lag_6`, `speed_lag_11`, `speed_rolling_mean`, `speed_rolling_std`, `speed_change`, `hour_sin`, `hour_cos`, `day_sin`, `day_cos`, `is_weekend`, `is_rush_hour`, `origin_is_zero`, `sensor_index`
- **Missing Input Policy:** `0.0` loop-detector dropouts masked to `NaN` in speed/lag inputs with `origin_is_zero` flag; train-only Z-score scaler applied consistently.

## 2. Test Set Performance & Baseline Comparison (`y_true > 0.0` mph)

| Dataset | Horizon | XGB MAE | XGB RMSE | XGB MAPE (%) | XGB sMAPE (%) | Best A18 Baseline MAE | MAE Improvement |
|---|---|---:|---:|---:|---:|---:|---:|
| `metr_la` (METR-LA) | 15min | 3.1482 | 5.6954 | 8.5209 | 7.1668 | 3.4925 (persistence) | +0.3443 mph (+9.86% vs persistence) |
| `metr_la` (METR-LA) | 30min | 3.8334 | 6.8837 | 11.0234 | 8.6807 | 4.1952 (persistence) | +0.3618 mph (+8.62% vs persistence) |
| `metr_la` (METR-LA) | 60min | 4.6796 | 8.0769 | 14.0452 | 10.4395 | 5.3631 (persistence) | +0.6835 mph (+12.74% vs persistence) |
| `pems_bay` (PEMS-BAY) | 15min | 1.4570 | 2.9717 | 3.1161 | 2.9247 | 1.5912 (persistence) | +0.1342 mph (+8.43% vs persistence) |
| `pems_bay` (PEMS-BAY) | 30min | 1.9579 | 4.1171 | 4.5084 | 3.9709 | 2.1713 (persistence) | +0.2134 mph (+9.83% vs persistence) |
| `pems_bay` (PEMS-BAY) | 60min | 2.5121 | 5.1279 | 6.0977 | 5.0566 | 3.0398 (persistence) | +0.5277 mph (+17.36% vs persistence) |

## 3. Sensor-Wise Test MAE Distribution & Top Features

### `metr_la` (METR-LA)
- **15min** (`best_iter=None`, `train_samples=2,000,000`): sensor MAE min/median/p90/max = 1.2637/2.8574/4.6374/5.8791 mph | Top features: `traffic_speed` (0.4600), `speed_lag_1` (0.4108), `speed_rolling_mean` (0.0276), `speed_change` (0.0228), `speed_lag_2` (0.0123)
- **30min** (`best_iter=None`, `train_samples=2,000,000`): sensor MAE min/median/p90/max = 1.3904/3.5685/5.6971/8.0417 mph | Top features: `traffic_speed` (0.4305), `speed_lag_1` (0.3826), `speed_rolling_mean` (0.0275), `speed_change` (0.0230), `speed_lag_2` (0.0196)
- **60min** (`best_iter=None`, `train_samples=2,000,000`): sensor MAE min/median/p90/max = 1.6683/4.3763/7.0308/10.6415 mph | Top features: `traffic_speed` (0.3714), `speed_lag_1` (0.3306), `speed_lag_2` (0.0407), `hour_cos` (0.0302), `hour_sin` (0.0301)

### `pems_bay` (PEMS-BAY)
- **15min** (`best_iter=None`, `train_samples=2,000,000`): sensor MAE min/median/p90/max = 0.2001/1.369/2.0258/4.9167 mph | Top features: `traffic_speed` (0.5243), `speed_lag_1` (0.4086), `speed_change` (0.0226), `hour_cos` (0.0079), `hour_sin` (0.0059)
- **30min** (`best_iter=None`, `train_samples=2,000,000`): sensor MAE min/median/p90/max = 0.271/1.8478/2.7761/5.6911 mph | Top features: `traffic_speed` (0.4696), `speed_lag_1` (0.3976), `speed_change` (0.0272), `hour_cos` (0.0192), `hour_sin` (0.0186)
- **60min** (`best_iter=None`, `train_samples=2,000,000`): sensor MAE min/median/p90/max = 0.4046/2.4012/3.5604/7.0442 mph | Top features: `traffic_speed` (0.3796), `speed_lag_1` (0.3492), `hour_sin` (0.0545), `is_rush_hour` (0.0423), `hour_cos` (0.0412)

## 4. Limitations
- Operates purely on per-sensor temporal/lag features without road-graph spatial neighbor features (sensor GPS coordinates are absent in the repository).
- Sensor-level `sensor_index` is dataset-specific and not transferable across datasets.
