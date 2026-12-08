# ROADGUARD — Local ML Demonstration Dashboard

**Entry File:** [`dashboard/ml_dashboard.py`](file:///e:/PROJECTS/ROADGUARD-1/dashboard/ml_dashboard.py)  
**Service Layer:** [`dashboard/dashboard_service.py`](file:///e:/PROJECTS/ROADGUARD-1/dashboard/dashboard_service.py)  
**Test Suite:** [`backend/tests/test_ml_dashboard.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/tests/test_ml_dashboard.py)

---

## 1. Dashboard Architecture

The ROADGUARD ML Demonstration Dashboard is a lightweight, standalone **Streamlit** interface layered cleanly over ROADGUARD's HTTP-independent Python ML modules:

```
dashboard/ml_dashboard.py       (5-page Streamlit UI + Altair charts)
        │
        ▼
dashboard/dashboard_service.py  (thin orchestration & provenance tagging; zero duplicated ML logic)
        │
        ├──▶ backend/app/ml/registry/       (MODEL_CARD_ENTRIES, ArtifactManager)
        ├──▶ backend/app/ml/traffic/        (XGBoost, LSTM, Persistence, ForecastingConfig, Data Splits)
        ├──▶ backend/app/ml/accident_risk/  (AccidentRiskEngine, load_trained_risk_model, test.parquet)
        ├──▶ backend/app/ml/anomaly/        (AnomalyEventService, AnomalyBaselineStats, conditional_z_baseline)
        ├──▶ backend/app/ml/evaluation/     (EvaluationRecord & regression evaluation)
        └──▶ reports/ml/evaluation/         (final_evaluation_results.json + PNG plots)
```

No FastAPI server, PostgreSQL/Redis database, RAG vector store, or Next.js production frontend is required. All predictions run directly through saved artifacts and frozen preprocessing pipelines.

---

## 2. Dependencies & Installation

Verified on `Python 3.13.7` (`C:\Python313\python.exe`):
- **Dashboard UI:** `streamlit` (`1.52.1`), `altair` (`6.0.0`)
- **Core ML & Data:** `numpy` (`2.2.6`), `pandas` (`2.3.3`), `scipy` (`1.16.3`), `scikit-learn` (`1.8.0`), `xgboost` (`3.4.1`), `shap` (`0.52.0`), `joblib` (`1.5.2`), `matplotlib` (`3.10.8`), `tensorflow` (`2.20.0`)

Install all required UI + core ML packages locally if starting from a fresh environment:

```bash
pip install streamlit altair numpy pandas scipy scikit-learn xgboost shap joblib matplotlib tensorflow pyarrow
```

*(Note: Optional GIS/tracking packages `osmnx`, `geopandas`, `shapely`, and `mlflow` are not installed; graph forecasting models remain blocked in A21.)*

---

## 3. Startup Command (Local Execution)

Run from the repository root (`e:\PROJECTS\ROADGUARD-1`):

```bash
streamlit run dashboard/ml_dashboard.py
```

Or explicitly via the verified Python `3.13` interpreter:

```bash
python -B -m streamlit run dashboard/ml_dashboard.py --server.headless true --server.port 8501
```

Open `http://localhost:8501` in a local browser. No cloud connection is needed once dependencies and local artifacts are present.

---

## 4. Dashboard Pages & Capabilities

### Page 1 — ML Overview (`1. ML Overview`)
- Reads live counts dynamically from `MODEL_CARD_ENTRIES`, `BLOCKED_OR_EXCLUDED_CATALOGUE_MODELS`, and `ArtifactManager` (never hardcoded):
  - Models implemented, trained binary models & validated bundle ratio (`13/13`), inference-ready count, evaluated model count, and blocked/excluded count.
- Displays last recorded evaluation timestamp (`generated_at_utc`) from `reports/ml/evaluation/final_evaluation_results.json`, plus graceful warnings if reports are absent.
- Shows interactive tables for Active Model Inventory, Blocked/Excluded Models, and Available Datasets/Splits.

### Page 2 — Traffic Forecasting (`2. Traffic Forecasting`)
- Select model (`xgboost`, `lstm`, `persistence`, or blocked `graph_wavenet`), dataset (`metr_la`, `pems_bay`), and horizon (`15m`, `30m`, `60m`).
- Displays held-out **MAE, RMSE, $R^2$, MAPE** from the canonical evaluation report.
- Runs real inference either on **Held-Out Test Sequences** (`HELD_OUT_TEST_SAMPLE`) or **Documented Demo / Custom JSON Sequences** (`DEMONSTRATION_INPUT` / `NEW_USER_PREDICTION`).
- Renders interactive **Actual vs. Predicted** and **Stepwise Prediction Error (Residuals)** Altair charts, plus optional report PNGs.
- Selecting `graph_wavenet` halts cleanly with the A21 blocker explanation (`0/532` geocoded sensors, missing `road_network`).

### Page 3 — Accident Risk (`3. Accident Risk`)
- Displays an explicit `NOT_CALIBRATED` statistical scenario estimate warning (outputs are relative propensity scores inside the synthetic Kaggle dataset, not definitive safety assessments or calibrated probabilities).
- Supports `logistic_regression` (`A26.1.0-logreg`), `random_forest` (`A26.1.0-rf`), and `xgboost` (`A26.1.0-xgb`) with adjustable decision threshold.
- Accepts validated 12-field interactive scenario inputs (strictly checked by `AccidentRiskRequest`) or held-out `test.parquet` rows.
- Shows held-out **Accuracy, Balanced Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC**, an interactive **Confusion Matrix heatmap**, and ROC/PR evaluation plots.

### Page 4 — Anomaly Detection (`4. Anomaly Detection`)
- Explicit unsupervised caveat banner: `METR-LA` and `PEMS-BAY` carry **zero verified incident/crash labels**; flagged observations indicate statistical deviation (`STATISTICAL_ANOMALY` / `POSSIBLE_TRAFFIC_DISRUPTION`), not confirmed accidents. `<= 0.0 mph` dropouts are categorized cleanly as `SENSOR_OUTAGE_EXCLUDED`.
- Supports `isolation_forest` (primary), `conditional_z_baseline`, `autoencoder`, and `local_outlier_factor`.
- Runs over held-out telemetry windows or custom JSON sequences (including `-25 mph` abrupt-drop demo or `0.0 mph` outage test).
- Renders **Detected Score Timeline vs. Train p99 Threshold**, **Window Score Distribution Histogram**, **Observed Speed Timeline**, anomaly count/proportion metrics, and sensor metadata.

### Page 5 — Model Performance (`5. Model Performance`)
- Separates performance tables and comparison charts strictly by task domain (never combines regression, classification, and unsupervised telemetry into an arbitrary score):
  - **Traffic Forecasting:** MAE, MSE, RMSE, $R^2$, Explained Variance, MAPE across horizons & datasets.
  - **Accident Risk:** Accuracy, Balanced Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC, Brier Score.
  - **Anomaly Detection:** Valid observation counts, thresholds, overall/benign/abrupt-drop flag rates, percentiles (`p50`/`p95`/`p99`), and a strictly separated Controlled Synthetic Perturbation Benchmark table.
- Displays official Matplotlib report PNGs and verified local report artifact links under `reports/ml/evaluation/`.

---

## 5. Report & Artifact Locations

- **Evaluation JSON & Markdown:** [`reports/ml/evaluation/final_evaluation_results.json`](file:///e:/PROJECTS/ROADGUARD-1/reports/ml/evaluation/final_evaluation_results.json), [`reports/ml/evaluation/FINAL_ML_PERFORMANCE_REPORT.md`](file:///e:/PROJECTS/ROADGUARD-1/reports/ml/evaluation/FINAL_ML_PERFORMANCE_REPORT.md)
- **Evaluation CSVs:** `traffic_forecasting_metrics.csv`, `accident_risk_metrics.csv`, `anomaly_metrics.csv`, `overall_model_comparison.csv`
- **Evaluation Plots:** `reports/ml/evaluation/plots/*.png` (`8` plots)
- **Trained Model Bundles:** `models/traffic/`, `models/accident_risk/`, `models/anomaly/`

---

## 6. Known Limitations

1. **Graph WaveNet Blocked:** `Graph WaveNet`, `DCRNN`, and `STGCN` are blocked (`0/532` geocoded sensors and missing OSMnx `road_network/`).
2. **No Road-Segment Binding:** Traffic and anomaly views report verified sensor IDs (`road_id = None`).
3. **Uncalibrated Risk Estimates:** Accident risk outputs are uncalibrated relative scores trained on `784` clean Kaggle rows (`118` held-out test rows).
4. **Unlabeled Telemetry:** Anomaly detectors cannot report real-world incident Precision/Recall/F1 on `METR-LA`/`PEMS-BAY`.
5. **TensorFlow Latency:** Selecting `lstm` (Traffic) or `autoencoder` (Anomaly) loads TensorFlow (`2.20.0`), taking noticeably longer than CPU-native `XGBoost` or `IsolationForest`.

---

## 7. Troubleshooting

- **Missing Evaluation Report Warning on Page 1 / Page 5:** Run `python -B training/run_unified_evaluation.py` to regenerate `reports/ml/evaluation/final_evaluation_results.json`.
- **Keras Cache Permission Issue (`~/.keras`):** Automatically mitigated inside `dashboard/dashboard_service.py` by defaulting `KERAS_HOME` to a writable temporary directory (`<TEMP>/roadguard_keras`).
- **`Graph WaveNet` Error Banner on Page 2:** Expected behavior; switch to `XGBoost`, `LSTM`, or `Persistence`.
- **Risk Validation Error (`Driver_Experience cannot exceed Driver_Age`):** Ensure `Driver_Experience <= Driver_Age` and all numeric bounds match schema constraints.
