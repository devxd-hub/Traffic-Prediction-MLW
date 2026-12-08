# ROADGUARD — Central Model Catalogue (`A39`)

**Catalogue Version:** `A39.1.0`  
**Unified Registry & Discovery:** `backend/app/ml/registry/` (`ExperimentTracker`, `ArtifactManager`, `model_cards.py`)  
**Completion Audit:** `docs/ml/GROUP_A_COMPLETION_AUDIT.md`

---

## 1. Master Model Inventory Table

| Model Name | Model Family | Task | Dataset(s) | Version | Evaluation Status | Artifact Location | Inference Availability | Model Card | Current Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Persistence / Hist Mean / Seasonal Naive (24h)** | `traffic_forecasting` | Speed Forecast (`15/30/60m`) | `metr_la`, `pems_bay` | `baseline-a18` | Evaluated (`A18`, `A22`) | Algorithmic / none (`reports/traffic_forecasting/baseline_results.json`) | Opt-in `BASELINE_FALLBACK` (`A23`) | [traffic_baselines_a18.md](file:///E:/PROJECTS/ROADGUARD-1/docs/ml/model_cards/traffic_baselines_a18.md) | **Evaluated — Reference Baselines** |
| **XGBoost (`XGBRegressor`)** | `traffic_forecasting` | Speed Forecast (`15/30/60m`) | `metr_la`, `pems_bay` | `xgboost-3.4.1-{ds}` | Evaluated (`A19`, `A22` — **6/6 RMSE, 3/6 MAE wins**) | `models/traffic/xgboost/{metr_la,pems_bay}/` | **Production Ready (`TrafficForecastEngine`, A23)** | [traffic_xgboost.md](file:///E:/PROJECTS/ROADGUARD-1/docs/ml/model_cards/traffic_xgboost.md) | **Selected Primary (Inference)** |
| **LSTM (Multi-Horizon)** | `traffic_forecasting` | Speed Forecast (`[15,30,60]m`) | `metr_la`, `pems_bay` | `keras-lstm-{ds}-a20` | Evaluated (`A20`, `A22`) | `models/traffic/lstm/{metr_la,pems_bay}/` | Research helper only | [traffic_lstm.md](file:///E:/PROJECTS/ROADGUARD-1/docs/ml/model_cards/traffic_lstm.md) | **Evaluated — Secondary Comparator** |
| **Graph WaveNet** | `traffic_forecasting` | Spatio-Temporal Graph Forecast | `metr_la`, `pems_bay` | *Not applicable* | **Not trained / Not evaluated (`BLOCKED` in A21)** | None (`reports/traffic_forecasting/graph_readiness_audit.json`) | **Unavailable (`BLOCKED`)** | *No card (blocked — see A21 & A34)* | **BLOCKED (A21: 0/532 GPS coords)** |
| **Logistic Regression** | `accident_risk` | Relative Scenario Risk Score | `accident_prediction_india_kaggle` | `A26.1.0-logreg` | Evaluated (`A26`, `A27` — **ROC-AUC `0.6475`**, `NOT_CALIBRATED`) | `models/accident_risk/baseline/logistic_regression/` | **Ready (`AccidentRiskEngine`, A28, uncalibrated caveat)** | [accident_risk_logistic_regression.md](file:///E:/PROJECTS/ROADGUARD-1/docs/ml/model_cards/accident_risk_logistic_regression.md) | **Selected Primary (Inference)** |
| **Random Forest** | `accident_risk` | Relative Scenario Risk Score | `accident_prediction_india_kaggle` | `A26.1.0-rf` | Evaluated (`A26`, `A27` — ROC-AUC `0.6382`) | `models/accident_risk/baseline/random_forest/` | A26 loader only | [accident_risk_random_forest.md](file:///E:/PROJECTS/ROADGUARD-1/docs/ml/model_cards/accident_risk_random_forest.md) | **Evaluated — Comparator** |
| **XGBoost (Constrained)** | `accident_risk` | Relative Scenario Risk Score | `accident_prediction_india_kaggle` | `A26.1.0-xgb` | Evaluated (`A26`, `A27` — ROC-AUC `0.5797`) | `models/accident_risk/baseline/xgboost/` | A26 loader only | [accident_risk_xgboost.md](file:///E:/PROJECTS/ROADGUARD-1/docs/ml/model_cards/accident_risk_xgboost.md) | **Evaluated — Comparator** |
| **Conditional Z-Baseline** | `anomaly_detection` | Unsupervised Speed Anomaly | `metr_la`, `pems_bay` | `A30.1.0-conditional_z_baseline` | Audited (`A30`, `A31`, **no incident labels**) | `models/anomaly/{ds}/baseline_stats.npz` | Heuristic scorer (`score_observations_with_model`) | [anomaly_conditional_z_baseline.md](file:///E:/PROJECTS/ROADGUARD-1/docs/ml/model_cards/anomaly_conditional_z_baseline.md) | **Evaluated — Secondary Reference** |
| **Isolation Forest** | `anomaly_detection` | Unsupervised Speed Anomaly | `metr_la`, `pems_bay` | `A30.1.0-isolation_forest` | Audited (`A30`, `A31` — **lowest benign FP `0.0–0.01%`**) | `models/anomaly/{ds}/isolation_forest/` | **Production Ready (`AnomalyEventService`, A32)** | [anomaly_isolation_forest.md](file:///E:/PROJECTS/ROADGUARD-1/docs/ml/model_cards/anomaly_isolation_forest.md) | **Selected Primary (Inference)** |
| **Local Outlier Factor** | `anomaly_detection` | Unsupervised Speed Anomaly | `metr_la`, `pems_bay` | `A30.1.0-local_outlier_factor` | Partial (`A30` subsample only; **skipped A31 full test**) | `models/anomaly/{ds}/local_outlier_factor/` | Legacy loader only | [anomaly_local_outlier_factor.md](file:///E:/PROJECTS/ROADGUARD-1/docs/ml/model_cards/anomaly_local_outlier_factor.md) | **Evaluated — Deprecated / Rejected (A31)** |
| **Dense Autoencoder** | `anomaly_detection` | Unsupervised Speed Anomaly | `metr_la`, `pems_bay` | `A30.1.0-autoencoder` | Audited (`A30`, `A31` — `6.75–7.43%` benign FP) | `models/anomaly/{ds}/autoencoder/` | Legacy loader only | [anomaly_autoencoder.md](file:///E:/PROJECTS/ROADGUARD-1/docs/ml/model_cards/anomaly_autoencoder.md) | **Evaluated — Secondary / Not Selected** |

### Explicitly Excluded / Not Implemented Models (Zero Trained Artifacts)
- **LightGBM & CatBoost (`A26`):** Intentionally excluded (`549` train rows; packages absent).
- **LSTM Autoencoder (`A30`):** Intentionally excluded due to CPU cost and redundancy against engineered temporal/lag features.
- **DCRNN & STGCN (`A21`):** Evaluated conceptually against Graph WaveNet on paper only; never implemented or trained.

---

## 2. Recommended Discovery & Access Pattern for Group B and Group C

1. **Programmatic Model Card & Registry Discovery (`backend/app/ml/registry/`):**
   ```python
   from backend.app.ml.registry import (
       ArtifactManager,
       ExperimentTracker,
       get_model_card_path,
       list_documented_models,
       load_model_card_text,
   )

   # Group B RAG indexing: iterate documented model cards + disclaimers deterministically
   for entry in list_documented_models():
       markdown_doc = load_model_card_text(entry.model_key)

   # Group C Backend startup / status endpoints: inspect verified runtime artifacts
   mgr = ArtifactManager()
   bundle = mgr.resolve_bundle("traffic_forecasting", "xgboost", "metr_la")
   assert mgr.validate_bundle("traffic_forecasting", "xgboost", "metr_la").valid
   ```
2. **Production Inference Contracts (No Direct Model File Hardcoding Needed):**
   - Forecasting: `TrafficForecastEngine` (`backend/app/ml/traffic/inference.py`)
   - Accident Risk: `AccidentRiskEngine` (`backend/app/ml/accident_risk/inference.py`)
   - Anomaly Events: `AnomalyEventService` (`backend/app/ml/anomaly/events.py`)
   - Explainability: `RoadguardExplainer` + `standardize_explanation` (`backend/app/explainability/`)
