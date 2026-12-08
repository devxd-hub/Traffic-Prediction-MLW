# ROADGUARD A18 — Baseline Traffic Forecasting Report

Generated At (UTC): `2026-12-07T09:58:14.965871+00:00`

## Baselines Evaluated
1. **Persistence:** Latest valid observed speed at or within 60-min window before origin `t`.
2. **Historical Mean:** Per-sensor mean speed fitted strictly on `train` split (zero-dropouts masked).
3. **Seasonal Naive (24h):** Observation at `target_ts - 24 hours` (strictly in past relative to origin `t`).

## Test Set Performance (`y_true > 0.0` mph)

| Dataset | Horizon | Model | MAE (mph) | RMSE (mph) | MAPE (%) | sMAPE (%) | Evaluated Samples |
|---|---|---|---:|---:|---:|---:|---:|
| `metr_la` (METR-LA) | 15min | Persistence | 3.4925 | 6.3871 | 8.5944 | 7.8443 | 1,246,634 |
| `metr_la` (METR-LA) | 15min | Historical Mean | 7.5166 | 11.9345 | 24.8149 | 15.8407 | 1,246,634 |
| `metr_la` (METR-LA) | 15min | Seasonal Naive (24h) | 5.7845 | 10.9680 | 16.4338 | 12.7789 | 1,246,634 |
| `metr_la` (METR-LA) | 30min | Persistence | 4.1952 | 8.0055 | 10.8284 | 9.4813 | 1,246,016 |
| `metr_la` (METR-LA) | 30min | Historical Mean | 7.5179 | 11.9365 | 24.8231 | 15.8443 | 1,246,016 |
| `metr_la` (METR-LA) | 30min | Seasonal Naive (24h) | 5.7858 | 10.9703 | 16.4392 | 12.7826 | 1,246,016 |
| `metr_la` (METR-LA) | 60min | Persistence | 5.3631 | 10.2809 | 14.4959 | 12.1085 | 1,244,780 |
| `metr_la` (METR-LA) | 60min | Historical Mean | 7.5204 | 11.9406 | 24.8397 | 15.8515 | 1,244,780 |
| `metr_la` (METR-LA) | 60min | Seasonal Naive (24h) | 5.7884 | 10.9748 | 16.4502 | 12.7900 | 1,244,780 |
| `pems_bay` (PEMS-BAY) | 15min | Persistence | 1.5912 | 3.3859 | 3.2303 | 3.1508 | 3,386,608 |
| `pems_bay` (PEMS-BAY) | 15min | Historical Mean | 5.4056 | 9.3350 | 13.8864 | 9.9357 | 3,386,608 |
| `pems_bay` (PEMS-BAY) | 15min | Seasonal Naive (24h) | 3.3614 | 7.7032 | 7.7248 | 6.7144 | 3,386,608 |
| `pems_bay` (PEMS-BAY) | 30min | Persistence | 2.1713 | 4.9480 | 4.6400 | 4.3835 | 3,385,633 |
| `pems_bay` (PEMS-BAY) | 30min | Historical Mean | 5.4059 | 9.3355 | 13.8876 | 9.9363 | 3,385,633 |
| `pems_bay` (PEMS-BAY) | 30min | Seasonal Naive (24h) | 3.3614 | 7.7035 | 7.7251 | 6.7146 | 3,385,633 |
| `pems_bay` (PEMS-BAY) | 60min | Persistence | 3.0398 | 6.9842 | 6.8231 | 6.1941 | 3,383,683 |
| `pems_bay` (PEMS-BAY) | 60min | Historical Mean | 5.4069 | 9.3373 | 13.8918 | 9.9385 | 3,383,683 |
| `pems_bay` (PEMS-BAY) | 60min | Seasonal Naive (24h) | 3.3622 | 7.7051 | 7.7277 | 6.7166 | 3,383,683 |

## Validation Set Performance (`y_true > 0.0` mph)

| Dataset | Horizon | Model | MAE (mph) | RMSE (mph) | MAPE (%) | sMAPE (%) | Evaluated Samples |
|---|---|---|---:|---:|---:|---:|---:|
| `metr_la` (METR-LA) | 15min | Persistence | 3.2266 | 6.0186 | 7.8176 | 7.1102 | 659,381 |
| `metr_la` (METR-LA) | 15min | Historical Mean | 7.5177 | 11.6458 | 23.8677 | 15.4235 | 659,381 |
| `metr_la` (METR-LA) | 15min | Seasonal Naive (24h) | 5.8870 | 11.5041 | 16.1036 | 12.9307 | 659,381 |
| `metr_la` (METR-LA) | 30min | Persistence | 3.8294 | 7.5191 | 9.8250 | 8.5331 | 658,768 |
| `metr_la` (METR-LA) | 30min | Historical Mean | 7.5113 | 11.6333 | 23.8203 | 15.4047 | 658,768 |
| `metr_la` (METR-LA) | 30min | Seasonal Naive (24h) | 5.8870 | 11.5051 | 16.0992 | 12.9269 | 658,768 |
| `metr_la` (METR-LA) | 60min | Persistence | 4.8003 | 9.5943 | 12.9931 | 10.7480 | 657,549 |
| `metr_la` (METR-LA) | 60min | Historical Mean | 7.4944 | 11.5993 | 23.6825 | 15.3548 | 657,549 |
| `metr_la` (METR-LA) | 60min | Seasonal Naive (24h) | 5.8836 | 11.5018 | 16.0695 | 12.9087 | 657,549 |
| `pems_bay` (PEMS-BAY) | 15min | Persistence | 1.6939 | 3.6070 | 3.5306 | 3.4418 | 1,692,468 |
| `pems_bay` (PEMS-BAY) | 15min | Historical Mean | 5.8161 | 10.1881 | 15.9109 | 10.9138 | 1,692,468 |
| `pems_bay` (PEMS-BAY) | 15min | Seasonal Naive (24h) | 3.3655 | 7.8088 | 8.1894 | 6.8091 | 1,692,468 |
| `pems_bay` (PEMS-BAY) | 30min | Persistence | 2.3792 | 5.4000 | 5.2519 | 4.9238 | 1,691,493 |
| `pems_bay` (PEMS-BAY) | 30min | Historical Mean | 5.8173 | 10.1897 | 15.9141 | 10.9162 | 1,691,493 |
| `pems_bay` (PEMS-BAY) | 30min | Seasonal Naive (24h) | 3.3659 | 7.8095 | 8.1890 | 6.8102 | 1,691,493 |
| `pems_bay` (PEMS-BAY) | 60min | Persistence | 3.4361 | 7.8112 | 8.0452 | 7.1552 | 1,689,543 |
| `pems_bay` (PEMS-BAY) | 60min | Historical Mean | 5.8196 | 10.1935 | 15.9233 | 10.9213 | 1,689,543 |
| `pems_bay` (PEMS-BAY) | 60min | Seasonal Naive (24h) | 3.3668 | 7.8118 | 8.1916 | 6.8128 | 1,689,543 |
