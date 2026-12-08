# ROADGUARD A22 — Unified Traffic Forecast Model Evaluation Report

Generated At (UTC): `2026-12-07T10:43:26.376015+00:00`

## 1. Evaluation Consistency Policy
- **Target Variable:** `traffic_speed` (`mph`)
- **Missing-Value Policy:** 0.0 loop-detector dropouts and NaN targets excluded identically across all models (y_true > 0.0).
- **Aligned Test Period:** All models are evaluated on identical test origins [val_end + 11 .. T) so LSTM's 60-minute history window stays strictly inside the test split without val leakage.
  - `metr_la` (METR-LA): `2012-06-04 05:40:00` to `2012-06-27 23:55:00` (6,844 origins; skipped 11 warm-up steps)
  - `pems_bay` (PEMS-BAY): `2017-05-25 20:15:00` to `2017-06-30 23:55:00` (10,413 origins; skipped 11 warm-up steps)

## 2. Unified Model Comparison (`y_true > 0.0` mph)

| Model | Dataset | Horizon | MAE (mph) | RMSE (mph) | MAPE / sMAPE (%) | Samples | Infer (s) | Size (MB) |
|---|---|---|---:|---:|---|---:|---:|---:|
| Persistence | METR-LA | 15min | 3.4946 | 6.3913 | 8.6028 / 7.8514 | 1,244,368 | 2.0012 | 0.0000 |
| Historical Mean | METR-LA | 15min | 7.5212 | 11.9419 | 24.8453 / 15.8539 | 1,244,368 | 0.002 | 0.0000 |
| Seasonal Naive (24h) | METR-LA | 15min | 5.7892 | 10.9763 | 16.4537 / 12.7924 | 1,244,368 | 0.1865 | 0.0000 |
| XGBoost | METR-LA | 15min | 3.1498 | 5.6969 | 8.5285 / 7.1735 | 1,244,368 | 0.6005 | 1.3547 |
| LSTM (Multi-Horizon) | METR-LA | 15min | 3.2233 | 6.0242 | 9.1692 / 7.3779 | 1,244,368 | 17.0749 | 0.4210 |
| Persistence | METR-LA | 30min | 4.1980 | 8.0110 | 10.8399 / 9.4904 | 1,243,750 | 2.0012 | 0.0000 |
| Historical Mean | METR-LA | 30min | 7.5222 | 11.9438 | 24.8532 / 15.8572 | 1,243,750 | 0.002 | 0.0000 |
| Seasonal Naive (24h) | METR-LA | 30min | 5.7895 | 10.9779 | 16.4576 / 12.7944 | 1,243,750 | 0.1706 | 0.0000 |
| XGBoost | METR-LA | 30min | 3.8336 | 6.8822 | 11.0244 / 8.6832 | 1,243,750 | 0.5958 | 1.3793 |
| LSTM (Multi-Horizon) | METR-LA | 30min | 3.6970 | 7.1623 | 10.7212 / 8.3893 | 1,243,750 | 17.0749 | 0.4210 |
| Persistence | METR-LA | 60min | 5.3649 | 10.2840 | 14.5010 / 12.1154 | 1,242,514 | 2.0012 | 0.0000 |
| Historical Mean | METR-LA | 60min | 7.5233 | 11.9454 | 24.8605 / 15.8603 | 1,242,514 | 0.002 | 0.0000 |
| Seasonal Naive (24h) | METR-LA | 60min | 5.7888 | 10.9787 | 16.4566 / 12.7944 | 1,242,514 | 0.1721 | 0.0000 |
| XGBoost | METR-LA | 60min | 4.6742 | 8.0669 | 14.0307 / 10.4316 | 1,242,514 | 0.5876 | 1.3990 |
| LSTM (Multi-Horizon) | METR-LA | 60min | 4.6028 | 8.9146 | 13.6408 / 10.3000 | 1,242,514 | 17.0749 | 0.4210 |
| Persistence | PEMS-BAY | 15min | 1.5904 | 3.3840 | 3.2295 / 3.1495 | 3,383,033 | 0.071 | 0.0000 |
| Historical Mean | PEMS-BAY | 15min | 5.4072 | 9.3379 | 13.8933 / 9.9392 | 3,383,033 | 0.0052 | 0.0000 |
| Seasonal Naive (24h) | PEMS-BAY | 15min | 3.3625 | 7.7058 | 7.7287 / 6.7174 | 3,383,033 | 0.2615 | 0.0000 |
| XGBoost | PEMS-BAY | 15min | 1.4552 | 2.9680 | 3.1125 / 2.9211 | 3,383,033 | 0.9587 | 1.2437 |
| LSTM (Multi-Horizon) | PEMS-BAY | 15min | 1.5719 | 3.1970 | 3.4577 / 3.1663 | 3,383,033 | 39.6233 | 0.4210 |
| Persistence | PEMS-BAY | 30min | 2.1701 | 4.9454 | 4.6393 / 4.3817 | 3,382,058 | 0.071 | 0.0000 |
| Historical Mean | PEMS-BAY | 30min | 5.4077 | 9.3390 | 13.8957 / 9.9404 | 3,382,058 | 0.0052 | 0.0000 |
| Seasonal Naive (24h) | PEMS-BAY | 30min | 3.3630 | 7.7067 | 7.7302 / 6.7186 | 3,382,058 | 0.2335 | 0.0000 |
| XGBoost | PEMS-BAY | 30min | 1.9556 | 4.1134 | 4.5013 / 3.9682 | 3,382,058 | 0.973 | 1.2588 |
| LSTM (Multi-Horizon) | PEMS-BAY | 30min | 1.9172 | 4.2375 | 4.3473 / 3.8733 | 3,382,058 | 39.6233 | 0.4210 |
| Persistence | PEMS-BAY | 60min | 3.0388 | 6.9825 | 6.8235 / 6.1929 | 3,380,108 | 0.071 | 0.0000 |
| Historical Mean | PEMS-BAY | 60min | 5.4086 | 9.3409 | 13.9001 / 9.9427 | 3,380,108 | 0.0052 | 0.0000 |
| Seasonal Naive (24h) | PEMS-BAY | 60min | 3.3638 | 7.7079 | 7.7325 / 6.7205 | 3,380,108 | 0.2918 | 0.0000 |
| XGBoost | PEMS-BAY | 60min | 2.5022 | 5.1076 | 6.0666 / 5.0394 | 3,380,108 | 1.0292 | 1.3042 |
| LSTM (Multi-Horizon) | PEMS-BAY | 60min | 2.5842 | 5.8759 | 6.0686 / 5.2306 | 3,380,108 | 39.6233 | 0.4210 |

### Graph Model Status (`Graph WaveNet (A21)`): **BLOCKED**
- No sensor GPS coordinates (latitude/longitude) exist in sensor_metadata_inventory.csv (0/532 sensors geocoded); METR-LA and PEMS-BAY sensors cannot be snapped to road segments.; Constructed A14 road graph not found at E:\PROJECTS\ROADGUARD-1\datasets\processed\road_network (live OSMnx road extraction for METR-LA / PEMS-BAY has not been executed).

## 3. Best Model Per Dataset & Horizon

| Dataset | Horizon | Best by MAE | Best by RMSE |
|---|---|---|---|
| `metr_la` (METR-LA) | 15min | **XGBoost** | **XGBoost** |
| `metr_la` (METR-LA) | 30min | **LSTM (Multi-Horizon)** | **XGBoost** |
| `metr_la` (METR-LA) | 60min | **LSTM (Multi-Horizon)** | **XGBoost** |
| `pems_bay` (PEMS-BAY) | 15min | **XGBoost** | **XGBoost** |
| `pems_bay` (PEMS-BAY) | 30min | **LSTM (Multi-Horizon)** | **XGBoost** |
| `pems_bay` (PEMS-BAY) | 60min | **XGBoost** | **XGBoost** |

## 4. Error Analysis & Sensor-Wise Insights (30min Horizon)

### `metr_la` (METR-LA)
- **Persistence**: Congested(<35mph) MAE=9.7118, Moderate(35-55) MAE=7.5575, FreeFlow(>=55) MAE=2.9377 | RushHour MAE=5.1998 vs OffPeak MAE=3.6806 | OriginZeroDropout MAE=6.9453 vs CleanOrigin MAE=4.1481 | Sensor MAE min/med/p90/max=1.5061/3.9131/6.1054/8.0649
- **XGBoost**: Congested(<35mph) MAE=11.0902, Moderate(35-55) MAE=5.9104, FreeFlow(>=55) MAE=2.5412 | RushHour MAE=4.8622 vs OffPeak MAE=3.3023 | OriginZeroDropout MAE=7.1571 vs CleanOrigin MAE=3.7732 | Sensor MAE min/med/p90/max=1.3777/3.579/5.6879/8.0093
- **LSTM (Multi-Horizon)**: Congested(<35mph) MAE=11.0796, Moderate(35-55) MAE=6.9263, FreeFlow(>=55) MAE=2.2078 | RushHour MAE=4.662 vs OffPeak MAE=3.1986 | OriginZeroDropout MAE=6.1847 vs CleanOrigin MAE=3.6518 | Sensor MAE min/med/p90/max=1.2658/3.4861/5.6631/7.7659

### `pems_bay` (PEMS-BAY)
- **Persistence**: Congested(<35mph) MAE=8.1459, Moderate(35-55) MAE=7.6161, FreeFlow(>=55) MAE=1.5518 | RushHour MAE=3.1759 vs OffPeak MAE=1.67 | OriginZeroDropout MAE=0.9968 vs CleanOrigin MAE=2.1702 | Sensor MAE min/med/p90/max=0.2544/2.1211/3.1077/6.4962
- **XGBoost**: Congested(<35mph) MAE=9.1083, Moderate(35-55) MAE=6.3495, FreeFlow(>=55) MAE=1.3516 | RushHour MAE=2.8203 vs OffPeak MAE=1.5257 | OriginZeroDropout MAE=1.2009 vs CleanOrigin MAE=1.9557 | Sensor MAE min/med/p90/max=0.2624/1.8468/2.7828/5.7333
- **LSTM (Multi-Horizon)**: Congested(<35mph) MAE=8.6341, Moderate(35-55) MAE=7.1725, FreeFlow(>=55) MAE=1.2777 | RushHour MAE=2.7373 vs OffPeak MAE=1.5094 | OriginZeroDropout MAE=0.9466 vs CleanOrigin MAE=1.9173 | Sensor MAE min/med/p90/max=0.2894/1.7983/2.7556/5.6186

## 5. Final Practical Model Selection: **XGBoost**
- **MAE Wins (out of 6):** {'XGBoost': 3, 'LSTM (Multi-Horizon)': 3}
- **RMSE Wins (out of 6):** {'XGBoost': 6, 'LSTM (Multi-Horizon)': 0}
- **Average Test Inference Duration (s):** {'XGBoost': 0.7908, 'LSTM (Multi-Horizon)': 28.3491}
- **Total Saved Model Size (MB):** {'XGBoost': 7.9397, 'LSTM (Multi-Horizon)': 0.842}
- **Rationale:** XGBoost leads overall (3 MAE / 6 RMSE wins for XGBoost vs. 3 MAE / 0 RMSE wins for LSTM across 6 dataset-horizon pairs), with average test inference of 0.7908s (XGBoost) vs. 28.3491s (LSTM) and total footprint 7.9397 MB (XGBoost) vs. 0.842 MB (LSTM).

## 6. Limitations
- Graph WaveNet (`A21`) remains blocked due to absent sensor GPS coordinates and unextracted regional road graphs.
- `METR-LA` contains `~12.1%` masked/zero test targets (vs. `~0.06%` in `PEMS-BAY`), explaining higher overall MAE/RMSE and elevated origin-dropout errors.
