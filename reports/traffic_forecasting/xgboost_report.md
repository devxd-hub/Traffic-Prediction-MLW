# ROADGUARD A19 — XGBoost Traffic Forecasting Report

Generated At (UTC): `2026-12-07T10:12:11.736448+00:00`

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
| `metr_la` (METR-LA) | 15min | 3.1476 | 5.6926 | 8.5187 | 7.1663 | 3.4925 (persistence) | +0.3449 mph (+9.88% vs persistence) |
| `metr_la` (METR-LA) | 30min | 3.8307 | 6.8765 | 11.0105 | 8.6742 | 4.1952 (persistence) | +0.3645 mph (+8.69% vs persistence) |
| `metr_la` (METR-LA) | 60min | 4.6733 | 8.0641 | 14.0217 | 10.4269 | 5.3631 (persistence) | +0.6898 mph (+12.86% vs persistence) |
| `pems_bay` (PEMS-BAY) | 15min | 1.4554 | 2.9683 | 3.1126 | 2.9212 | 1.5912 (persistence) | +0.1358 mph (+8.53% vs persistence) |
| `pems_bay` (PEMS-BAY) | 30min | 1.9563 | 4.1141 | 4.5010 | 3.9687 | 2.1713 (persistence) | +0.2150 mph (+9.90% vs persistence) |
| `pems_bay` (PEMS-BAY) | 60min | 2.5020 | 5.1067 | 6.0644 | 5.0382 | 3.0398 (persistence) | +0.5378 mph (+17.69% vs persistence) |

## 3. Sensor-Wise Test MAE Distribution & Top Features

### `metr_la` (METR-LA)
- **15min** (`best_iter=None`, `train_samples=2,000,000`): sensor MAE min/median/p90/max = 1.2786/2.8481/4.6472/5.8984 mph | Top features: `traffic_speed` (0.4615), `speed_lag_1` (0.4077), `speed_rolling_mean` (0.0283), `speed_change` (0.0235), `origin_is_zero` (0.0137)
- **30min** (`best_iter=None`, `train_samples=2,000,000`): sensor MAE min/median/p90/max = 1.378/3.5767/5.6805/7.9999 mph | Top features: `traffic_speed` (0.4312), `speed_lag_1` (0.3809), `speed_rolling_mean` (0.0256), `speed_change` (0.0237), `speed_lag_2` (0.0202)
- **60min** (`best_iter=None`, `train_samples=2,000,000`): sensor MAE min/median/p90/max = 1.654/4.4243/7.0015/10.7017 mph | Top features: `traffic_speed` (0.3697), `speed_lag_1` (0.3404), `speed_lag_2` (0.0420), `hour_cos` (0.0391), `hour_sin` (0.0238)

### `pems_bay` (PEMS-BAY)
- **15min** (`best_iter=None`, `train_samples=2,000,000`): sensor MAE min/median/p90/max = 0.1993/1.3672/2.0214/4.9395 mph | Top features: `traffic_speed` (0.5313), `speed_lag_1` (0.4033), `speed_change` (0.0234), `hour_cos` (0.0101), `speed_rolling_mean` (0.0046)
- **30min** (`best_iter=None`, `train_samples=2,000,000`): sensor MAE min/median/p90/max = 0.2622/1.8462/2.7811/5.7334 mph | Top features: `traffic_speed` (0.4727), `speed_lag_1` (0.3919), `hour_cos` (0.0273), `speed_change` (0.0265), `is_rush_hour` (0.0147)
- **60min** (`best_iter=None`, `train_samples=2,000,000`): sensor MAE min/median/p90/max = 0.3753/2.3877/3.5892/6.9813 mph | Top features: `traffic_speed` (0.3888), `speed_lag_1` (0.3367), `hour_cos` (0.0577), `hour_sin` (0.0481), `is_rush_hour` (0.0354)

## 4. Limitations
- Operates purely on per-sensor temporal/lag features without road-graph spatial neighbor features (sensor GPS coordinates are absent in the repository).
- Sensor-level `sensor_index` is dataset-specific and not transferable across datasets.
