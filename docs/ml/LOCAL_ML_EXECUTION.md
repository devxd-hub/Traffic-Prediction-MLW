# ROADGUARD — Local ML Execution Guide

**CLI Entry Point:** `python -B -m training.ml_runner <command> [options]`  
**Implementation:** [`training/ml_runner.py`](file:///e:/PROJECTS/ROADGUARD-1/training/ml_runner.py)  
**Test Suite:** [`backend/tests/test_ml_runner.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/tests/test_ml_runner.py)

---

## 1. Purpose & Independence

`training/ml_runner.py` executes and inspects all ROADGUARD Group A ML models **locally in pure Python without starting**:
- FastAPI (`backend/app/main.py`)
- PostgreSQL / Redis databases
- RAG / LLM pipelines
- The Next.js frontend

All predictions, preprocessing transforms, validations, and evaluations reuse existing production modules (`backend/app/ml/traffic/`, `backend/app/ml/accident_risk/`, `backend/app/ml/anomaly/`, `backend/app/ml/evaluation/`, `backend/app/ml/registry/`). Nothing is re-implemented inside the runner.

---

## 2. Python Environment & Dependencies

| Component | Verified State | Notes |
|---|---|---|
| Active Python Runtime | `C:\Python313\python.exe` (`Python 3.13.7`) | [`pyproject.toml`](file:///e:/PROJECTS/ROADGUARD-1/pyproject.toml) declares `requires-python = ">=3.14"`, while all core ROADGUARD ML bundles and inference tests were trained and verified on Python `3.13.7`. |
| Core Installed Packages | `numpy 2.2.6`, `pandas 2.3.3`, `scipy 1.16.3`, `scikit-learn 1.8.0`, `xgboost 3.4.1`, `shap 0.52.0`, `joblib 1.5.2`, `networkx 3.6.1`, `matplotlib 3.10.8`, `tensorflow 2.20.0` | Verified live via `python -B -m training.ml_runner status --strict`. |
| TensorFlow Cache (`KERAS_HOME`) | Auto-set to `<TEMP>/roadguard_keras` when unset | Prevents read-only HOME permission failures when loading `.keras` models (`LSTM`, `Autoencoder`). |
| Missing / Optional GIS & Tracking | `osmnx`, `geopandas`, `shapely`, `mlflow`, `lightgbm` | Not installed; GIS/OSMnx road-graph extraction (`A14–A16`) and `Graph WaveNet` (`A21`) are **BLOCKED**. |

Run the built-in environment audit at any time:

```bash
python -B -m training.ml_runner status
python -B -m training.ml_runner status --strict --save
```

---

## 3. Data Provenance & Output Tagging Policy

The runner strictly isolates and tags four execution categories so real model metrics and test inputs are never conflated:

1. **`HELD_OUT_TEST_SAMPLE`** — Real observations sliced directly from prepared held-out test splits (`metr_la_test.npz`, `pems_bay_test.npz`, `datasets/processed/accident_risk/splits/test.parquet`). Ground-truth targets and real errors are reported when available.
2. **`REAL_MODEL_USER_INPUT`** — Real saved model inference executed over user-supplied `--input-json` or complete CLI scenario flags after strict schema validation.
3. **`SYNTHETIC_SMOKE_TEST`** — Deterministic built-in smoke-test payload (`--smoke`) used strictly for offline smoke verification; never reported as real telemetry evaluation metrics.
4. **`HISTORICAL_EVALUATION_METRICS`** (`--show-saved`) vs **Live Held-Out Evaluation** (`evaluate --scope ...`) — Cached summaries from `reports/ml/evaluation/final_evaluation_results.json` are clearly separated from live held-out re-evaluation runs.

---

## 4. Available Commands & Examples

### A. Inspect Available & Blocked Models (`list`)

```bash
python -B -m training.ml_runner list
python -B -m training.ml_runner list --family traffic_forecasting --save
```

Lists every registered ROADGUARD catalogue model (trained, non-parametric baselines, research comparators, and explicitly blocked/excluded candidates such as `Graph WaveNet`) with training status, artifact validation count (`13/13` binary bundles), evaluation status, and inference availability.

---

### B. Traffic Speed Forecasting (`predict-traffic`)

- **Datasets:** `metr_la`, `pems_bay`
- **Models:** `xgboost` (selected primary), `lstm` (held-out tensor slice comparator), `persistence` (baseline), `graph_wavenet` (returns exit code `1` with A21 blocker details)
- **Horizons:** `15`, `30`, `60` minutes

Print exact JSON input contract:

```bash
python -B -m training.ml_runner predict-traffic --dataset metr_la --print-sample-input
```

Sample schema (`historical_observations` requires `12` continuous 5-minute steps matching `ForecastRequest`):

```json
{
  "dataset_id": "metr_la",
  "sensor_id": "773869",
  "historical_observations": [
    {"timestamp": "2012-06-10T08:00:00", "traffic_speed": 64.5},
    "... 12 steps total ..."
  ]
}
```

Run commands:

```bash
# 1. Held-out test slice prediction + actual targets + slice MAE/RMSE/MAPE
python -B -m training.ml_runner predict-traffic --dataset metr_la --model xgboost --horizon 15 --test-index 0 --test-slice-len 3

# 2. Custom user JSON prediction
python -B -m training.ml_runner predict-traffic --dataset metr_la --model xgboost --horizon 15 --input-json path/to/traffic_input.json --output-json reports/ml/runner/traffic.json

# 3. LSTM held-out checkpoint comparison
python -B -m training.ml_runner predict-traffic --dataset metr_la --model lstm --horizon 30 --test-index 0

# 4. Expected clean failure for blocked Graph WaveNet (returns exit code 1)
python -B -m training.ml_runner predict-traffic --dataset metr_la --model graph_wavenet
```

Verified held-out output excerpt (`metr_la`, `xgboost`, `15m`, `--test-index 0 --test-slice-len 3`):
- Sensor `773869`: `MAE = 1.9303 mph`, `RMSE = 2.0204 mph`, `MAPE = 2.898636%` (`Road mapping: None (0/532 geocoded)`).

---

### C. Scenario-Based Accident Risk Prediction (`predict-risk`)

- **Models:** `logistic_regression` (primary, `A26.1.0-logreg`), `random_forest` (`A26.1.0-rf`), `xgboost` (`A26.1.0-xgb`)
- **Important Caveat:** All accident-risk models output **uncalibrated relative risk propensity scores (`NOT_CALIBRATED`)**, trained on the clean synthetic Kaggle road-scenario dataset (`accident_prediction_india`). They do **not** produce calibrated real-world crash probabilities or map to road segments.

Print exact 12-field schema:

```bash
python -B -m training.ml_runner predict-risk --print-sample-input
```

Run commands:

```bash
# 1. Held-out test split row inspection (test.parquet)
python -B -m training.ml_runner predict-risk --model logistic_regression --test-index 0

# 2. User JSON scenario prediction (12 required raw fields; rejects partial payloads)
python -B -m training.ml_runner predict-risk --model logistic_regression --input-json path/to/risk_input.json

# 3. Direct CLI scenario flags (all 12 required if any flag is given)
python -B -m training.ml_runner predict-risk --model xgboost --weather Rainy --road-type Highway --time-of-day Evening --traffic-density 2.0 --speed-limit 80.0 --number-of-vehicles 4.0 --driver-alcohol 0.0 --road-condition Wet --vehicle-type Car --driver-age 28.0 --driver-experience 5.0 --road-light-condition "Artificial Light"
```

---

### D. Traffic Anomaly Detection (`detect-anomaly`)

- **Datasets:** `metr_la`, `pems_bay`
- **Models:** `isolation_forest` (primary `A30.1.0-isolation_forest`), `conditional_z_baseline`, `autoencoder`, `local_outlier_factor`
- **Important Caveats:**
  - `METR-LA` and `PEMS-BAY` have **zero verified incident/crash ground-truth labels**; outputs are unsupervised statistical deviation scores (`STATISTICAL_ANOMALY`, `POSSIBLE_TRAFFIC_DISRUPTION`), never confirmed crashes.
  - Zero or missing speeds (`<= 0.0 mph`) are strictly classified as `SENSOR_OUTAGE_EXCLUDED` with `anomaly_score = null`.

Print exact input schemas (time-series `observations` window OR precomputed `10`-feature vector matching `ANOMALY_FEATURE_NAMES`):

```bash
python -B -m training.ml_runner detect-anomaly --dataset metr_la --print-sample-input
```

Run commands:

```bash
# 1. Held-out test telemetry window
python -B -m training.ml_runner detect-anomaly --dataset metr_la --model isolation_forest --test-index 0 --window-steps 3

# 2. User JSON sequence or outage detection
python -B -m training.ml_runner detect-anomaly --dataset metr_la --model isolation_forest --input-json path/to/anomaly_input.json --save

# 3. Synthetic smoke test (-25 mph slowdown shock)
python -B -m training.ml_runner detect-anomaly --dataset metr_la --model isolation_forest --smoke
```

---

### E. Model Evaluation (`evaluate`)

- **Live evaluation (`--scope all|traffic|accident_risk|anomaly`)** writes CSV, JSON, and Markdown artifacts under `reports/ml/runner/evaluation/` by default (pass `--out-dir reports/ml/evaluation` only if intentionally regenerating canonical reports).
- **Read-only historical inspection (`--show-saved`)** displays cached metrics from `reports/ml/evaluation/final_evaluation_results.json`.

```bash
# Inspect saved Group A evaluation metrics immediately
python -B -m training.ml_runner evaluate --scope all --show-saved

# Re-run live held-out Accident Risk evaluation
python -B -m training.ml_runner evaluate --scope accident_risk

# Re-run full live evaluation across Traffic, Risk, and Anomaly (skips blocked Graph WaveNet)
python -B -m training.ml_runner evaluate --scope all
```

---

### F. Environment & Readiness Check (`status`)

```bash
python -B -m training.ml_runner status --strict --output-json reports/ml/runner/status.json
```

---

## 5. Error Handling & Exit Codes

All errors return process exit code `1` with an actionable message written to `stderr`:
- Blocked / unimplemented model (`--model graph_wavenet`) -> explicit A21 sensor geocoding & missing `road_network` explanation.
- Missing or malformed `--input-json` -> explicit file path / JSON parse failure.
- Partial CLI flags or invalid ranges/categories (e.g., `Driver_Experience > Driver_Age`) -> rejected cleanly without inventing missing feature values.
- Out-of-bounds `--test-index` / `--sensor-index` -> reports valid index bounds.

---

## 6. Known Limitations

1. **Graph Models Unavailable:** `Graph WaveNet`, `DCRNN`, and `STGCN` cannot run because `0/532` sensors are geocoded and `osmnx` / `geopandas` / `shapely` + `road_network` artifacts are absent.
2. **No Road-Segment ID Binding:** Both traffic forecasting (`road_id=None`) and anomaly detection (`road_segment_id=None`) operate solely on verified sensor IDs (`773869`, `400001`, etc.).
3. **Uncalibrated Accident Risk Scores:** `predict-risk` outputs relative propensity scores inside the synthetic Kaggle training distribution (`NOT_CALIBRATED`).
4. **TensorFlow Runtime Warnings:** Loading `LSTM` or `Autoencoder` initializes TensorFlow (`2.20.0`), which is slower than CPU-native `XGBoost`, `LogisticRegression`, or `IsolationForest`.
