# Model Card — Traffic Forecasting Heuristic Baselines (Persistence, Historical Mean, Seasonal Naive 24h)

## A. Model Identity
- **Model Name:** `Persistence`, `Historical Mean`, `Seasonal Naive (24h)`
- **Model Family:** `traffic_forecasting` (Heuristic Baselines)
- **Model Version:** `baseline-a18`
- **Experiment / Run Identifiers:** `A18` runs under `roadguard/traffic_forecasting/baselines` (`d32b4e11...`, `10a42700...`, `ab351c8f...`, `05fd761b...`, `60e8917b...`, `cae707bd...`)
- **Current Status:** **Evaluated — Reference Baselines (`Persistence` also available as explicit `BASELINE_FALLBACK` in A23)**

## B. Purpose
- **What it does:** Generates fast reference multi-horizon speed predictions (`15`, `30`, `60` min) using deterministic historical rules (`Persistence`: latest valid observation; `Historical Mean`: train-only per-sensor mean; `Seasonal Naive 24h`: value at `target_ts - 24h`).
- **Intended Task:** Benchmarking ML forecasting models (`XGBoost`, `LSTM`) on `traffic_speed` (`mph`).
- **Intended Users:** ML researchers auditing skill gain; `Persistence` acts as explicit opt-in fallback (`allow_baseline_fallback=True`) in `TrafficForecastEngine`.

## C. Training Data
- **Datasets:** `metr_la` (`METR-LA`) and `pems_bay` (`PEMS-BAY`) prepared splits (`A17`)
- **Geographical Coverage:** Los Angeles highways (`207` sensors, no GPS coords) and San Francisco Bay Area (`325` sensors, no GPS coords)
- **Time Period:** `METR-LA` `2012-03-01` to `2012-06-27` (`34,272` steps); `PEMS-BAY` `2017-01-01` to `2017-06-30` (`52,116` steps), 5-min sampling
- **Target Variable:** `traffic_speed` (`mph`)
- **Important Features:** `traffic_speed` lag history and discrete timestamp offsets (1D per-sensor series)

## D. Methodology
- **Algorithm:** Non-parametric historical lookup / per-sensor train-mean aggregation (`backend/app/ml/traffic/baselines.py`)
- **Preprocessing:** `0.0 mph` loop-detector dropouts masked (`zero_is_missing=True`); chronological `70/10/20` splits (`metr_la`: `23,990 / 3,427 / 6,855`; `pems_bay`: `36,481 / 5,211 / 10,424`)
- **Hyperparameters:** Zero tunable ML parameters (`seasonal_period_minutes = 1440`, `history_window_steps = 12`)

## E. Evaluation (`y_true > 0.0` mph, Aligned Test Origins `[val_end + 11 .. T)`)
- **Persistence Test MAE / RMSE (`15m` / `30m` / `60m`):**
  - `METR-LA`: `3.4946 / 6.3913`, `4.1980 / 8.0110`, `5.3649 / 10.2840`
  - `PEMS-BAY`: `1.5904 / 3.3840`, `2.1701 / 4.9454`, `3.0388 / 6.9825`
- **Seasonal Naive (24h) Test MAE / RMSE (`15m` / `30m` / `60m`):**
  - `METR-LA`: `5.7892 / 10.9763`, `5.7895 / 10.9779`, `5.7888 / 10.9787`
  - `PEMS-BAY`: `3.3625 / 7.7058`, `3.3630 / 7.7067`, `3.3638 / 7.7079`
- **Historical Mean Test MAE (`15m`):** `METR-LA` `~7.5+` (val `7.5177`), `PEMS-BAY` Not re-tabulated separately in summary (outperformed by Persistence and XGBoost across all splits).
- **Thresholds / Calibration:** Not applicable (point-speed heuristics).

## F. Artifacts
- **Model Artifact Location:** None (`0.0000 MB` — algorithmic rules + in-memory train means; no serialized model binary)
- **Preprocessing / Config:** `datasets/processed/traffic_forecasting/metadata/{metr_la,pems_bay}_split_info.json`
- **Evaluation Reports:** `reports/traffic_forecasting/baseline_results.json`, `reports/traffic_forecasting/baseline_report.md`, `reports/traffic_forecasting/model_comparison.json`
- **Inference Module:** `backend/app/ml/traffic/inference.py` (`_predict_baseline_fallback`, opt-in only)

## G. Explainability
- **Supported Method:** Not applicable (trivial deterministic rule; no SHAP explainer registered).

## H. Limitations
- Cannot anticipate non-stationary regime transitions (rush-hour onset/recovery) or upstream congestion waves.
- Fails if all 12 recent steps equal `0.0 mph` (outage).
- Zero spatial or road-network topology awareness (`0/532` GPS coordinates).

## I. Intended Use
- **Appropriate:** Benchmarking ML models; explicit emergency fallback (`BASELINE_FALLBACK` status).
- **Unsupported:** Primary operational forecasting where A19 `XGBoost` is available.
- **Maintenance:** Frozen `baseline-a18`; maintained in `backend/app/ml/traffic/baselines.py`.
