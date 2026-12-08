# ROADGUARD — Unified ML Evaluation Framework (`EVAL.1.0.0`)

**Module Location:** `backend/app/ml/evaluation/` (`schemas.py`, `metrics.py`, `reporting.py`, `__init__.py`)  
**Evaluation Runner:** `training/run_unified_evaluation.py`  
**Reports Target Directory:** `reports/ml/evaluation/`  
**Verification Suite:** `backend/tests/evaluation/test_unified_evaluation_framework.py`  
**Dependencies Added:** **None** (uses installed `scikit-learn 1.8.0`, `numpy`, `pandas`, `matplotlib 3.10.8`)

---

## 1. Architecture & Consistent `EvaluationRecord` Contract

Every evaluator returns a unified immutable `EvaluationRecord` (`schema_version = "EVAL.1.0.0"`), ensuring uniform downstream logging, model comparison, JSON/CSV/Markdown serialization, and zero cross-domain metric misuse:

| Field | Type | Description |
| :--- | :--- | :--- |
| `evaluation_id` | `str` | UUID4 identifying a single evaluation run. |
| `schema_version` | `str` | `"EVAL.1.0.0"`. |
| `model_name` | `str` | Evaluated estimator name (`"XGBoost"`, `"logistic_regression"`, `"isolation_forest"`, etc.). |
| `model_version` | `str` | Immutable model version string matching `ArtifactManager`. |
| `task` | `str` | `"traffic_forecasting_regression"`, `"accident_risk_classification"`, `"anomaly_detection_unsupervised"`, or `"anomaly_detection_synthetic_benchmark"`. |
| `dataset_reference` | `str` | Source dataset ID (`"metr_la"`, `"pems_bay"`, `"accident_prediction_india_kaggle"`, etc.). |
| `evaluation_split` | `str` | Split evaluated (`"val"`, `"test"`, `"synthetic_benchmark"`). |
| `target` | `str` | Target variable or benchmark label source. |
| `horizon_minutes` | `Optional[int]` | Horizon in minutes (`15`, `30`, `60`) for traffic forecasting only; `None` otherwise. |
| `metrics` | `Dict[str, Any]` | Domain-appropriate `sklearn.metrics` dictionary computed strictly from predictions & targets. |
| `baseline_comparison` | `Optional[Dict]` | Optional improvement deltas vs baseline (`delta_mae`, `mae_improvement_pct`, etc.). |
| `evaluation_timestamp` | `str` | Strict UTC ISO-8601 timestamp (`+00:00`). |
| `warnings` | `Tuple[str, ...]` | Imbalance caveats, single-class omissions, excluded zero targets, or unlabeled warnings. |

---

## 2. Supported Models & Metric Taxonomy

### 2.1 Traffic Forecasting — Regression (`evaluate_regression`, `evaluate_multi_horizon_regression`)
- **Supported Models:** A18 Baselines (`Persistence`, `Historical Mean`, `Seasonal Naive 24h`), A19 `XGBoost` (`15m`, `30m`, `60m`), A20 `LSTM` (`[15m, 30m, 60m]`). *(A21 `Graph WaveNet` is `BLOCKED` and excluded.)*
- **Input Requirements:** Aligned NumPy arrays `y_true`, `y_pred` (same shape, finite `y_pred`; optional `y_baseline_pred`), `zero_is_missing` flag (`True` masks `0.0 mph` loop-detector dropouts).
- **Metrics Computed (`sklearn.metrics`):**
  - **MAE** (`mean_absolute_error`)
  - **MSE** (`mean_squared_error`)
  - **RMSE** (`root_mean_squared_error`)
  - **$R^2$** (`r2_score`; omitted cleanly if targets are constant)
  - **Explained Variance** (`explained_variance_score`; omitted if constant targets)
  - **MAPE (%)** (`mean_absolute_percentage_error * 100`, computed **strictly on non-zero targets `|y_true| > 1e-8`**; returns `None` with explicit warning if all valid targets equal zero)
- **Baseline Comparison:** Calculates `mae_improvement`, `mae_improvement_pct`, `rmse_improvement`, and boolean win flags against supplied baseline predictions.
- **Limitations:** Classification accuracy is never used; MAPE remains sensitive near small positive speeds (`< 5 mph`).

### 2.2 Accident Risk — Classification, Probability & Calibration (`evaluate_classification`, `evaluate_calibration`, `evaluate_threshold_sweep`)
- **Supported Models:** A26 `logistic_regression` (**A27 selected primary**), `random_forest`, `xgboost`.
- **Input Requirements:** 1D integer labels `y_true`, discrete `y_pred_class` and/or `y_prob` (1D positive-class scores or 2D `(N, K)` multiclass probabilities).
- **Metrics Computed (`sklearn.metrics`):**
  - **Accuracy** (`accuracy_score`) & **Balanced Accuracy** (`balanced_accuracy_score`) — warns explicitly when minority class share `< 0.35` so accuracy is never reported alone on imbalanced splits.
  - **Precision**, **Recall**, **F1-Score** (`precision_score`, `recall_score`, `f1_score`; binary pos-class or multiclass macro).
  - **Confusion Matrix** (`confusion_matrix`) & full class-wise **Classification Report** (`classification_report(output_dict=True)` with support counts).
  - **ROC-AUC** (`roc_auc_score`) & **PR-AUC / Average Precision** (`average_precision_score`) — safely returns `None` with explicit warning on single-class `y_true` splits or missing probabilities.
  - **Probability & Calibration (`evaluate_calibration`):** **Brier Score** (`brier_score_loss`), **Log Loss** (`log_loss`), `calibration_curve` bins, and **Expected Calibration Error (ECE)**.
  - **Threshold Sensitivity (`evaluate_threshold_sweep`):** Threshold-dependent Precision, Recall, F1, FPR, and predicted positive counts across configurable thresholds.
- **Limitations:** Synthetic/noisy Accident Risk labels (`ROC-AUC = 0.6475`, `NOT_CALIBRATED`) still cap discrimination regardless of metric suite.

### 2.3 Anomaly Detection — Unsupervised vs. Synthetic (`evaluate_anomaly_unsupervised`, `evaluate_anomaly_synthetic_or_labeled`)
- **Supported Models:** A30 `isolation_forest` (**A31 selected primary**), `conditional_z_baseline`, `autoencoder`, `local_outlier_factor` (subsample only).
- **Important Honesty Guarantee:** Real `METR-LA` / `PEMS-BAY` telemetry has **zero** ground-truth incident labels. `evaluate_anomaly_unsupervised()` explicitly sets `labelled_metrics_available = False`, omits supervised accuracy/precision/recall/F1, excludes `0.0 mph` sensor outages (`valid_mask`), and reports:
  - Score distribution quantiles (`min`, `p50`, `p90`, `p95`, `p99`, `max`, `mean`, `std`).
  - Detection flag rates at `selected_threshold` + multi-threshold sensitivity grid.
  - Benign free-flow false-positive candidate rate (`benign_mask`) & abrupt-drop capture rate (`abrupt_drop_mask`).
- **Controlled Synthetic Benchmarks Only:** `evaluate_anomaly_synthetic_or_labeled()` enforces `label_source in ("controlled_synthetic_perturbation", "verified_incident_labels")` before computing Precision, Recall, F1, Confusion Matrix, ROC-AUC, and PR-AUC.

---

## 3. Report Formats, Plotting & Verification Execution

- **Machine-Readable & Human-Readable Exports (`serialize_evaluation_reports`):** Writes unified JSON (`unified_evaluation.json`), flattened tabular CSV (`unified_evaluation.csv`), and formatted Markdown summary (`unified_evaluation.md`) to `reports/ml/evaluation/`.
- **Supported Matplotlib Plots (`backend/app/ml/evaluation/reporting.py`, `Agg` headless mode):**
  1. `plot_actual_vs_predicted` (regression scatter + ideal diagonal)
  2. `plot_residual_distribution` (histogram + zero-error marker)
  3. `plot_confusion_matrix` (`ConfusionMatrixDisplay`)
  4. `plot_roc_curve` (ROC + AUC legend)
  5. `plot_pr_curve` (Precision-Recall + prevalence line)
  6. `plot_calibration_curve` (reliability diagram + Brier score)
  7. `plot_anomaly_score_distribution` (clipped histogram + threshold line)
- **Runner Entrypoint (`training/run_unified_evaluation.py`):** Pre-validates model eligibility via `ArtifactManager` (`--check-only` confirmed `13 / 13` registered bundles eligible, `0` invalid, `Graph WaveNet` blocked). Full test-split execution is reserved for the next task.
