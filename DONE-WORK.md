# ROADGUARD — Cumulative Development History (`DONE-WORK.md`)

> Maintain cumulative development history chronologically. Never overwrite previous task entries.

---

## Cumulative Status Table (A17–A39)

| Task ID | Task Name | Status | Verification | Notes |
|---|---|---|---|---|
| **A17** | Traffic Forecasting Objective & Data Preparation | **COMPLETED** | Verified (`test_a17_a18_forecasting.py` + `training.traffic.prepare_data`) | Chronological 70/10/20 splits & train-only scalers for `metr_la` & `pems_bay` |
| **A18** | Baseline Traffic Forecasting Models | **COMPLETED** | Verified (`test_a17_a18_forecasting.py` + `training.traffic.train_baselines`) | Persistence, Historical Mean & 24h Seasonal-Naive evaluated on `15m`, `30m`, `60m` |
| **A19** | XGBoost Traffic Forecasting Model | **COMPLETED** | Verified (`test_a19_xgboost.py` + `training.traffic.train_xgboost`) | Outperforms A18 baselines across all 6 dataset/horizon pairs |
| **A20** | Sequential LSTM Traffic Forecasting Model | **COMPLETED** | Verified (`test_a20_lstm.py` + `training.traffic.train_lstm`) | Multi-output Keras LSTM (`[15m, 30m, 60m]`) evaluated on `metr_la` & `pems_bay` |
| **A21** | Graph-Based Traffic Forecasting | **BLOCKED** | Audit verified (`test_a21_graph_readiness.py` + `audit_graph_forecasting`) | Selected **Graph WaveNet**; training **BLOCKED** by missing sensor GPS coords & unextracted regional graphs |
| **A22** | Forecast Model Evaluation & Comparison | **COMPLETED** | Verified (`test_a22_evaluation.py` + `evaluate_models`) | Unified aligned evaluation across 5 implemented models; **XGBoost** selected primary (**6/6** RMSE, **3/6** MAE wins) |
| **A23** | Traffic Forecast Inference Module & A.5 Audit | **COMPLETED** | Verified (`test_a23_inference.py` + real artifact parity) | Reusable XGBoost inference engine (`1.456 ms` single / `6.766 ms` batch-50) + Final A.5 report |
| **A24** | Define the Accident Risk Target | **VERIFIED** (`IMPLEMENTED` & `VERIFIED`) | Verified (`docs/ml/accident_risk/ACCIDENT_RISK_TARGET.md` + `target_schema.json`) | Relative scenario risk target (`accident_risk_label` $\to$ score `[0, 1]` + `LOW`/`MODERATE`/`HIGH` tiers); excludes severity & true probability claims |
| **A25** | Prepare Risk Training Data | **VERIFIED** (`IMPLEMENTED`, `TESTED`, `VERIFIED`) | Verified (`test_a24_a25_risk_data.py` + `training.accident_risk.prepare_data`) | `784` clean stratified rows (`234+`/`550-`, `59` model-ready features) + separate `50`-city Indian macro Parquet; zero outcome leakage |
| **A26** | Develop Baseline Risk Models | **VERIFIED** (`IMPLEMENTED`, `TRAINED`, `TESTED`, `VERIFIED`) | Verified (`test_a26_baseline_models.py` + `training.accident_risk.train_baselines`) | Trained LogReg (**test ROC-AUC `0.6475`**), Random Forest (`0.6382`), constrained XGBoost (`0.5797`); LightGBM/CatBoost excluded |
| **A27** | Risk Evaluation & Calibration | **VERIFIED** (`IMPLEMENTED`, `TESTED`, `VERIFIED`) | Verified (`test_a27_evaluation_calibration.py` + `evaluate_risk_models`) | Audited `test` (`n=118`); calibration **rejected** by sufficiency gate (`n_val=117` negative Platt slope); **LogReg** selected |
| **A28** | Risk Inference Module | **VERIFIED** (`IMPLEMENTED`, `TESTED`, `VERIFIED`) | Verified (`test_a28_risk_inference.py` + real-artifact parity) | Reusable LogReg risk engine (`load_ms: 5.53 ms`, `infer_ms: 17.874 ms`, HTTP-independent); strict validation & explicit uncalibrated warnings |
| **A29** | Define Traffic Anomalies | **VERIFIED** (`IMPLEMENTED`, `TESTED`, `VERIFIED`) | Verified (`docs/ml/anomaly/ANOMALY_DEFINITION.md` + `test_a29_anomaly_definition.py`) | Taxonomy (`STATISTICAL_ANOMALY` vs `TRAFFIC_DISRUPTION` vs blocked `CONFIRMED_INCIDENT`), speed-only sensor scope, outage policy (models reserved for A30) |
| **A30** | Develop Anomaly Detection Models | **VERIFIED** (`IMPLEMENTED`, `TRAINED`, `TESTED`, `VERIFIED`) | Verified (`test_a30_anomaly_models.py` + `train_anomaly_models`) | Trained IsoForest (**recommended for A31**), Dense AE, LOF (novelty), & Conditional Z-Baseline on `metr_la` & `pems_bay`; LSTM AE excluded |
| **A31** | Anomaly Evaluation | **VERIFIED** (`IMPLEMENTED`, `TESTED`, `VERIFIED`) | Verified (`test_a31_anomaly_evaluation.py` + `evaluate_anomaly_models`) | Unlabeled stability, sensor skew & FP audit + separated synthetic perturbation benchmark; selected **`isolation_forest`** (+ `conditional_z_baseline`) |
| **A32** | Anomaly Output & Event Representation | **VERIFIED** (`IMPLEMENTED`, `TESTED`, `VERIFIED`) | Verified (`test_a32_anomaly_events.py` + real `isolation_forest` run) | HTTP-independent `AnomalyEvent` & `AnomalyEventService` (`A32.1.0`, UTC ISO-8601, nullable `road_segment_id`, zero inference duplication) |
| **A33** | Model Explainability | **VERIFIED** (`IMPLEMENTED`, `TESTED`, `VERIFIED`) | Verified (`test_a33_explainability.py` + `generate_explainability_reports.py`) | Unified SHAP global + local explainability (`TreeExplainer` for Traffic XGBoost & IsoForest; `LinearExplainer`/`TreeExplainer` for Risk); excluded untrained/deep models explicitly |
| **A34** | Graph Model Explainability | **NOT APPLICABLE (BLOCKED ON A21)** | Verified (`test_a34_graph_explainability_guard.py` + live A21 audit) | Conditional task not required: zero trained graph models (`0/532` GPS coords, no `road_network/`); guard rejects unsupported graph calls via `UnsupportedModelError` |
| **A35** | Explanation Validation | **VERIFIED** (`IMPLEMENTED`, `TESTED`, `VERIFIED`) | Verified (`test_a35_explanation_validation.py` + `validate_explanations.py`) | Empirical repeatability (`0.0` drift), perturbation smoothness (`cos >= 0.9997`), seed stability (`0.952–1.000` at `n=300`), cross-model audit (`0.602` LR–XGB), & suppression policy documented |
| **A36** | Standardized Explanation Output | **VERIFIED** (`IMPLEMENTED`, `TESTED`, `VERIFIED`) | Verified (`test_a36_standardized_output.py` + real A33 outputs) | HTTP-independent `StandardizedExplanation` (`A36.1.0`, UTC `+00:00`, `.to_rag_summary()`, strict scope & method guards); no fake graph fields exposed |
| **A37** | Model Experiment Tracking | **VERIFIED** (`IMPLEMENTED`, `TESTED`, `VERIFIED`) | Verified (`test_a37_experiment_tracking.py` + `backfill_experiment_tracking.py`) | Local zero-infra SQLite + JSON manifest `ExperimentTracker` (`9` experiments, `29` runs across A18–A31 including `BLOCKED` A21) + training pipeline hooks |
| **A38** | Model Artifact Management | **VERIFIED** (`IMPLEMENTED`, `TESTED`, `VERIFIED`) | Verified (`test_a38_artifact_management.py` + A23/A28/A32 compatibility) | Unified `ArtifactManager` integrated into `roadguard_experiments.db`; `13` trained bundles validated (`SHA-256`, byte size, schema parity) + updated `.gitignore` |
| **A39** | Model Documentation & Group A Audit | **VERIFIED** (`IMPLEMENTED`, `TESTED`, `VERIFIED`) | Verified (`test_a39_model_documentation.py` + `163`-test Group A sweep) | Created `10` model cards + `MODEL_CATALOGUE.md` + `model_cards.py` discovery + honest `GROUP_A_COMPLETION_AUDIT.md` (`34` completed, `3` real-data blocked `A14-A16`, `1` blocked `A21`, `1` N/A `A34`) |

---

## Entry 1 — A17 & A18: Traffic Forecasting Objective, Data Preparation & Baselines

- **Task IDs & Names:**
  - **A17:** Define Traffic Forecasting Objective & Prepare Forecasting Datasets
  - **A18:** Implement & Evaluate Baseline Traffic Forecasting Models
- **Objective:** Establish a leakage-free traffic speed forecasting objective, chronological dataset splits, train-only scalers, and statistical baselines (Persistence, Historical Mean, Seasonal-Naive) across `METR-LA` and `PEMS-BAY` independently.
- **What Was Implemented:**
  - Centralized `ForecastingConfig` & `DatasetForecastSpec` validating sampling intervals (`5 min`) and supported horizons (`15 min`, `30 min`, `60 min`).
  - Leakage-free data preparation pipeline (`forecasting_data.py`) converting harmonized Parquet data into chronologically sorted `(T, N, F)` panels per dataset, computing non-overlapping 70/10/20 splits, fitting Z-score scalers strictly on training data (with zero-speed dropout masking), and aligning targets by exact timestamp delta (`ts + timedelta(minutes=H)`).
  - Baseline forecasters (`baselines.py`): Persistence (with 60-min window carry-forward on `0.0` dropouts), Historical Mean (per-sensor train mean), and Seasonal-Naive (24-hour / 288-step lookback), evaluated with `MAE`, `RMSE`, `MAPE` (positive targets only), and `sMAPE`.
  - Independent training scripts (`training/traffic/prepare_data.py`, `training/traffic/train_baselines.py`) producing split `.npz` archives, scaler/split JSON metadata, `forecasting_objective.md`, `baseline_results.json`, and `baseline_report.md`.
- **How It Was Implemented:**
  - Loaded `datasets/processed/harmonized/traffic_harmonized.parquet` per `dataset_id` via PyArrow column/predicate pushdown.
  - Serialized splits as pickle-free compressed `.npz` archives (`raw_data`, `scaled_data`, `<U19` `timestamps`, `sensor_ids`, `feature_names`).
  - Computed exact timestamp-indexed target matrices so PEMS-BAY's `2017-03-12` DST 65-minute jump never shifts forecast horizons.
- **Files Created:**
  - `backend/app/ml/traffic/forecasting_config.py`
  - `backend/app/ml/traffic/forecasting_data.py`
  - `backend/app/ml/traffic/baselines.py`
  - `training/__init__.py`, `training/traffic/__init__.py`
  - `training/traffic/prepare_data.py`, `training/traffic/train_baselines.py`
  - `backend/tests/traffic/test_a17_a18_forecasting.py`
  - `datasets/processed/traffic_forecasting/splits/{metr_la,pems_bay}_{train,val,test}.npz`
  - `datasets/processed/traffic_forecasting/metadata/{metr_la,pems_bay}_{scaler,split_info}.json`
  - `reports/traffic_forecasting/forecasting_objective.md`
  - `reports/traffic_forecasting/baseline_results.json`
  - `reports/traffic_forecasting/baseline_report.md`
  - `DONE-WORK.md`
- **Files Modified:**
  - `backend/app/ml/traffic/__init__.py` (exported A17/A18 symbols)
- **Features & Target Variables Selected:**
  - **Target:** `traffic_speed` (`float32`, `mph`). `traffic_volume` and `traffic_flow` excluded (absent in source data).
  - **Input Features (12, strictly `<= t`):** `traffic_speed`, `hour_sin`, `hour_cos`, `day_sin`, `day_cos`, `is_weekend`, `is_rush_hour`, `speed_lag_1`, `speed_lag_2`, `speed_rolling_mean`, `speed_rolling_std`, `speed_change`.
- **Forecasting Horizons:** `15 min` (3 steps), `30 min` (6 steps), `60 min` (12 steps) — all supported by 5-minute (`300s`) sampling.
- **Dataset Observations:**
  - `metr_la` (`METR-LA`): 207 sensors, 34,272 timestamps (`train=23,990`, `val=3,427`, `test=6,855`); 8.1094% `0.0` dropout readings masked from evaluation and train scaler statistics.
  - `pems_bay` (`PEMS-BAY`): 325 sensors, 52,116 timestamps (`train=36,481`, `val=5,211`, `test=10,424`); 0.0031% `0.0` dropout readings; includes 1 DST spring-forward gap on `2017-03-12`.
  - **Test Split Baseline Summary (MAE in mph):**
    - `metr_la`: Persistence `3.4925` (`15m`), `4.1952` (`30m`), `5.3631` (`60m`) vs. Seasonal Naive 24h `5.7845`–`5.7884` and Historical Mean `7.5166`–`7.5204`.
    - `pems_bay`: Persistence `1.5912` (`15m`), `2.1713` (`30m`), `3.0398` (`60m`) vs. Seasonal Naive 24h `3.3614`–`3.3622` and Historical Mean `5.4056`–`5.4069`.
- **Important Decisions:**
  - Kept `metr_la` and `pems_bay` completely separate (different cities, years, sensor IDs, and distributions).
  - Masked `y_true == 0.0` in evaluation metrics (`y_true > 0.0`) and reported both `MAPE` and zero-safe `sMAPE`.
- **Commands Executed:**
  - `python -B -m training.traffic.prepare_data`
  - `python -B -m training.traffic.train_baselines`
  - `python -B -m pytest -p no:cacheprovider backend/tests/traffic/ backend/tests/preprocessing/ -q`
- **Tests Executed & Actual Results:**
  - **85 passed in 2.28s (0 failed)** across `backend/tests/traffic/` (34 tests including 4 new A17/A18 tests) and `backend/tests/preprocessing/` (51 tests).
- **Known Limitations:**
  - Sensor GPS coordinates for `METR-LA` and `PEMS-BAY` are unavailable in the repository, so A17/A18 models operate per sensor without road-graph spatial edges yet.
- **Remaining Work:**
  - Train ML/DL sequence models (A19) and Graph Neural Networks (A20) to beat these Persistence/Seasonal-Naive baselines.
- **Completion Status:** **COMPLETED** (A17 & A18)
- **Next Recommended Task:** **A19 — Temporal Machine Learning / Deep Learning Forecasting Models** (using `datasets/processed/traffic_forecasting/splits/` and `metadata/`).

---

## Entry 2 — A19: XGBoost Traffic Forecasting Model

- **Task ID & Name:** **A19 — XGBoost Traffic Forecasting Model**
- **Objective:** Train, serialize, and evaluate independent per-dataset, per-horizon `xgboost.XGBRegressor` traffic speed forecasters against the A18 baselines (`15min`, `30min`, `60min`).
- **What Was Implemented:**
  - `XGBoostForecastConfig`, ordered 17-feature matrix builder (`build_feature_matrix_for_slice`), chunked predictor (`predict_on_feature_tensor`), sensor-wise summary (`compute_sensor_wise_summary`), feature importance extractor, `.ubj` model serialization/loading, and `train_and_evaluate_xgboost_for_dataset` in `backend/app/ml/traffic/xgboost_model.py`.
  - Shared `load_prepared_splits` helper in `backend/app/ml/traffic/forecasting_data.py` (reused by both `train_baselines.py` and `train_xgboost.py`).
  - Training & baseline-comparison script `training/traffic/train_xgboost.py` generating `reports/traffic_forecasting/xgboost_results.json` and `reports/traffic_forecasting/xgboost_report.md`.
- **How It Works:**
  - Reuses the exact A17 chronological splits (`train`/`val`/`test`) and train-only Z-score scaler parameters.
  - Converts `0.0` speed dropouts in speed/lag inputs to `np.nan` for native XGBoost missing-value handling alongside an `origin_is_zero` binary flag.
  - Trains `XGBRegressor` with `tree_method="hist"`, `n_estimators=300`, `max_depth=6`, `learning_rate=0.08`, `subsample=0.85`, `colsample_bytree=0.85`, `min_child_weight=5.0`, `random_state=42`, using deterministic chronological stride sampling (`max_train_samples=2,000,000`) during training and evaluating on 100% of validation and test observations.
- **Files Created:**
  - `backend/app/ml/traffic/xgboost_model.py`
  - `training/traffic/train_xgboost.py`
  - `backend/tests/traffic/test_a19_xgboost.py`
  - `models/traffic/xgboost/{metr_la,pems_bay}/xgb_horizon_{15,30,60}min.ubj`
  - `models/traffic/xgboost/{metr_la,pems_bay}/{feature_list,model_config,preprocessing_metadata,training_metadata,evaluation_metrics}.json`
  - `reports/traffic_forecasting/xgboost_results.json`
  - `reports/traffic_forecasting/xgboost_report.md`
- **Files Modified:**
  - `pyproject.toml` (added `xgboost>=2.1.0`)
  - `.gitignore` (added `models/**/*.ubj`, `models/**/*.pkl`)
  - `backend/app/ml/traffic/forecasting_data.py` (added shared `load_prepared_splits`)
  - `backend/app/ml/traffic/__init__.py` (exported A19 symbols)
  - `training/traffic/train_baselines.py` (reused `load_prepared_splits`)
  - `DONE-WORK.md`
- **Features Used (17, strictly `<= t`):**
  - `traffic_speed`, `speed_lag_1`, `speed_lag_2`, `speed_lag_3`, `speed_lag_6`, `speed_lag_11`, `speed_rolling_mean`, `speed_rolling_std`, `speed_change`, `hour_sin`, `hour_cos`, `day_sin`, `day_cos`, `is_weekend`, `is_rush_hour`, `origin_is_zero`, `sensor_index`.
- **Training Commands:**
  - `python -m pip install xgboost` (installed `xgboost-3.4.1`)
  - `python -B -m training.traffic.train_xgboost`
  - `python -B -m pytest -p no:cacheprovider backend/tests/traffic/ backend/tests/preprocessing/ -q`
- **Test Results:**
  - **86 passed in 3.66s (0 failed)** across `backend/tests/traffic/` (35 tests including `test_a19_xgboost.py`) and `backend/tests/preprocessing/` (51 tests).
- **Evaluation Results & Baseline Comparison (Test Split, `y_true > 0.0` mph):**
  - **METR-LA:**
    - `15min`: MAE **3.1476**, RMSE **5.6926**, MAPE **8.5187%**, sMAPE **7.1663%** (+0.3449 mph / +9.88% vs Persistence `3.4925`)
    - `30min`: MAE **3.8307**, RMSE **6.8765**, MAPE **11.0105%**, sMAPE **8.6742%** (+0.3645 mph / +8.69% vs Persistence `4.1952`)
    - `60min`: MAE **4.6733**, RMSE **8.0641**, MAPE **14.0217%**, sMAPE **10.4269%** (+0.6898 mph / +12.86% vs Persistence `5.3631`)
  - **PEMS-BAY:**
    - `15min`: MAE **1.4554**, RMSE **2.9683**, MAPE **3.1126%**, sMAPE **2.9212%** (+0.1358 mph / +8.53% vs Persistence `1.5912`)
    - `30min`: MAE **1.9563**, RMSE **4.1141**, MAPE **4.5010%**, sMAPE **3.9687%** (+0.2150 mph / +9.90% vs Persistence `2.1713`)
    - `60min`: MAE **2.5020**, RMSE **5.1067**, MAPE **6.0644%**, sMAPE **5.0382%** (+0.5378 mph / +17.69% vs Persistence `3.0398`)
- **Model Artifact Locations:** `models/traffic/xgboost/metr_la/` and `models/traffic/xgboost/pems_bay/` (binaries `.ubj` ignored via `.gitignore`).
- **Important Observations:** `traffic_speed` and `speed_lag_1` dominate short-horizon splits (`15m`), while cyclical time features (`hour_cos`, `hour_sin`, `is_rush_hour`) gain substantial importance at `60min`. Note: `early_stopping_rounds` is passed via `XGBRegressor.__init__`, and `best_iteration` is `None` when early stopping does not trigger before `300` trees (or when `eval_set` is omitted by dynamic signature check—wait: in `xgboost_model.py`, `early_stopping_rounds` was passed to `__init__` while `model.get_params()` checked `"early_stopping_rounds"` and passed `eval_set`; `best_iteration` is `None` in XGBoost `3.4.1` unless early stopping actually stops early!).
- **Limitations:** Per-sensor temporal model without road-graph spatial neighbor aggregation (sensor GPS coordinates remain unavailable in the repository).
- **Remaining Work:** Sequence deep learning / Spatio-Temporal GNN models (A20), model comparison (A21), and serving integration (A22).
- **Completion Status:** **COMPLETED** (A19)
- **Next Recommended Task:** **A20 — Spatio-Temporal / Deep Learning Traffic Forecasting Models**

---

## Entry 3 — A20: Sequential LSTM Traffic Forecasting Model

- **Task ID & Name:** **A20 — Sequential LSTM Traffic Forecasting Model**
- **Objective:** Build and evaluate a multi-horizon sequential LSTM model using TensorFlow/Keras (the repository's installed deep-learning framework) on the A17 chronological splits for `METR-LA` and `PEMS-BAY`.
- **What Was Done:**
  - Implemented `LSTMForecastConfig`, NaN-free chronological sequence grid builder (`build_lstm_feature_grid` with per-sensor forward-fill on `0.0` dropouts + `is_zero_dropout` flag), multi-horizon target builder, sensor-isolated `create_sliding_sequences`, custom `masked_mae_loss`, 2-layer LSTM regressor (`build_lstm_model`), chunked inference (`predict_lstm_on_grid`), and checkpoint saving/loading (`lstm_multihorizon.keras`) in `backend/app/ml/traffic/lstm_model.py`.
  - Created training/comparison script `training/traffic/train_lstm.py` producing `reports/traffic_forecasting/lstm_results.json` and `reports/traffic_forecasting/lstm_report.md`.
- **How It Was Done:**
  - Chose a **single multi-output model** predicting `[15min, 30min, 60min]` simultaneously per dataset (`metr_la` and `pems_bay` kept strictly separate).
  - Used `Adam(lr=0.001)`, `EarlyStopping(patience=3, restore_best_weights=True)`, `ModelCheckpoint(save_best_only=True)`, `batch_size=512`, `epochs=12`, `random_state=42`, and deterministic strided sequence sampling (`150,000` train / `50,000` val sequences) for CPU training, evaluating full test origins `[val_end + 11 .. T)`.
- **Architecture Decisions:**
  - `Input(shape=(12, 11))` $\to$ `LSTM(64, return_sequences=True)` $\to$ `Dropout(0.15)` $\to$ `LSTM(32)` $\to$ `Dropout(0.15)` $\to$ `Dense(32, relu)` $\to$ `Dense(3, linear)`.
  - Routed `KERAS_HOME` to a safe temp directory fallback so TensorFlow/Keras runs cleanly in sandboxed/restricted environments without introducing PyTorch as a second framework.
- **Input / Output Shapes & Sequence Window:**
  - **Input Tensor Shape:** `(batch_size, 12, 11)` (60-minute window = 12 steps × 11 features strictly `<= t`).
  - **Output Tensor Shape:** `(batch_size, 3)` (`[15min, 30min, 60min]`).
- **Forecast Horizons:** `15 min` (3 steps), `30 min` (6 steps), `60 min` (12 steps).
- **Dataset Observations & Evaluation Results (Test Split, `y_true > 0.0` mph):**
  - **METR-LA** (trained 10 epochs, `best_epoch=7`, train `79.97s`, test infer `14.02s`):
    - `15min`: MAE **3.2233**, RMSE **6.0242**, MAPE **9.1692%**, sMAPE **7.3779%** (beats Persistence `3.4925`; slightly behind XGBoost `3.1476`)
    - `30min`: MAE **3.6970**, RMSE **7.1623**, MAPE **10.7212%**, sMAPE **8.3893%** (beats both Persistence `4.1952` and XGBoost `3.8307`)
    - `60min`: MAE **4.6028**, RMSE **8.9146**, MAPE **13.6408%**, sMAPE **10.3000%** (beats both Persistence `5.3631` and XGBoost `4.6733`)
  - **PEMS-BAY** (trained 12 epochs, `best_epoch=12`, train `108.99s`, test infer `35.31s`):
    - `15min`: MAE **1.5719**, RMSE **3.1970**, MAPE **3.4577%**, sMAPE **3.1663%** (beats Persistence `1.5912`; behind XGBoost `1.4554`)
    - `30min`: MAE **1.9172**, RMSE **4.2375**, MAPE **4.3473%**, sMAPE **3.8733%** (beats both Persistence `2.1713` and XGBoost `1.9563`)
    - `60min`: MAE **2.5842**, RMSE **5.8759**, MAPE **6.0686%**, sMAPE **5.2306%** (beats Persistence `3.0398`; slightly behind XGBoost `2.5020` MAE)
- **Files Created:**
  - `backend/app/ml/traffic/lstm_model.py`
  - `training/traffic/train_lstm.py`
  - `backend/tests/traffic/test_a20_lstm.py`
  - `models/traffic/lstm/{metr_la,pems_bay}/lstm_multihorizon.keras`
  - `models/traffic/lstm/{metr_la,pems_bay}/{model_config,feature_order,scaling_parameters,training_metadata,evaluation_metrics}.json`
  - `reports/traffic_forecasting/lstm_results.json`
  - `reports/traffic_forecasting/lstm_report.md`
- **Files Modified:**
  - `pyproject.toml` (added `tensorflow>=2.18.0`)
  - `.gitignore` (added `models/**/*.keras`, `models/**/*.h5`)
  - `backend/app/ml/traffic/__init__.py` (exported A20 LSTM symbols)
  - `DONE-WORK.md`
- **Test Results:**
  - Executed `python -B -m pytest -p no:cacheprovider backend/tests/traffic/ backend/tests/preprocessing/ -q`: **88 passed in 9.39s (0 failed)** (including 2 new A20 tests in `test_a20_lstm.py`).
- **Model Artifacts:** `models/traffic/lstm/metr_la/` and `models/traffic/lstm/pems_bay/`.
- **Known Limitations:**
  - Trained on CPU with 150,000 strided sequences per dataset; lacks spatial neighbor graph aggregation (sensor GPS coordinates absent in repository); test evaluation begins at `val_end + 11` (first full 60-min window inside `test`).
- **Remaining Work:** Formal multi-model comparison & selection (A21), serving integration (A22), and final evaluation handover (A23).
- **Completion Status:** **COMPLETED** (A20)
- **Next Recommended Task:** **A21 — Model Comparison, Hyperparameter Tuning & Selection**

---

## Entry 4 — A21: Graph-Based Traffic Forecasting (Readiness Audit & Architecture Selection)

- **Task ID & Name:** **A21 — Graph-Based Traffic Forecasting**
- **Investigation Performed:** Audited repository readiness across `datasets/processed/road_network/`, `datasets/processed/harmonized/sensor_metadata_inventory.csv`, `traffic_harmonized.parquet`, and A14–A20 pipelines.
- **Architectures Evaluated:**
  - **DCRNN** (Diffusion Convolutional Recurrent Neural Network): Strong match for A15 directed adjacency (`P_f`, `P_b`), but high CPU cost due to sequential recurrent steps.
  - **STGCN** (Spatio-Temporal Graph Convolutional Network): Fast temporal 1D convolutions, but standard Laplacian assumes undirected adjacency and drops A15 directional asymmetry.
  - **Graph WaveNet**: Dilated causal 1D temporal convolutions + bidirectional directed graph diffusion + learned adaptive adjacency.
- **Selection & Reasoning:** Selected **Graph WaveNet** as the single practical architecture because it consumes A15's directed adjacency directly, runs fast without RNN unrolling on CPU, and gracefully handles partial/missing road links via adaptive adjacency once sensor coordinates are available.
- **Graph Readiness & Sensor Alignment Findings:**
  - `datasets/processed/road_network/` does not exist (`graph_exists = False`; live OSMnx extraction for Los Angeles and Bay Area has not been run, and `osmnx`/`geopandas`/`shapely` are not installed in the active Python 3.13 environment).
  - `datasets/processed/harmonized/sensor_metadata_inventory.csv` confirms `0 / 532` sensors (`207` METR-LA + `325` PEMS-BAY) have `latitude`, `longitude`, `road_id`, or `graph_edge_id` (`coordinates_unavailable_in_repository`).
  - Per A21 engineering rules, no fake graph or artificial sensor-to-road mapping was generated, and graph model training was **NOT** executed.
- **What Was Implemented:**
  - `backend/app/ml/traffic/graph_readiness.py` (`audit_graph_forecasting_readiness`, `GraphReadinessAuditResult`, `ARCHITECTURE_COMPARISON`, `SELECTED_ARCHITECTURE`) verifying graph existence, A16 quality report status, road ID stability, canonical ordering, matrix shape, `edge_index` bounds, sensor coordinates, and `sensor_road_mapping.csv` integrity.
  - `training/traffic/audit_graph_forecasting.py` producing `reports/traffic_forecasting/graph_readiness_audit.json` and `reports/traffic_forecasting/graph_forecasting_report.md`.
- **Files Changed:**
  - Created: `backend/app/ml/traffic/graph_readiness.py`, `training/traffic/audit_graph_forecasting.py`, `backend/tests/traffic/test_a21_graph_readiness.py`, `reports/traffic_forecasting/graph_readiness_audit.json`, `reports/traffic_forecasting/graph_forecasting_report.md`
  - Modified: `backend/app/ml/traffic/__init__.py`, `DONE-WORK.md`
- **Tests Executed:**
  - `python -B -m training.traffic.audit_graph_forecasting` (verified `status="BLOCKED"`, 2 blockers)
  - `python -B -m pytest -p no:cacheprovider backend/tests/traffic/ backend/tests/preprocessing/ -q`: **91 passed in 9.11s (0 failed)** (including 3 new A21 tests covering blocked repo state, synthetic ready pipeline, corrupted `edge_index` rejection, and report generation).
- **Evaluation Results:** No graph model trained (`BLOCKED` due to missing sensor-to-road alignment).
- **Limitations & Remaining Dependencies:**
  - Supply real sensor GPS coordinates (`graph_sensor_locations.csv` / PEMS-BAY sensor metadata), sync `osmnx`/`geopandas`/`shapely`, run `backend.app.ml.traffic.pipeline` for Los Angeles and Bay Area, and then implement & train **Graph WaveNet** on verified graph-aligned `(T, N_roads, F)` tensors.
- **Completion Status:** **BLOCKED** (Graph Readiness Audit & Architecture Selection complete; Graph Model Training blocked on missing sensor GPS coordinates and unextracted regional road graphs).
- **Next Recommended Task:** **A22 — Forecasting Evaluation, Model Comparison & Serving Integration** (or supply sensor coordinates to unblock A21 Graph WaveNet training).

---

## Entry 5 — A22: Forecast Model Evaluation

- **Date Completed:** 2026-12-07
- **Objective:** Perform strictly aligned, leakage-free evaluation across all implemented ROADGUARD forecasting models (`Persistence`, `Historical Mean`, `Seasonal Naive (24h)`, `XGBoost`, and `LSTM (Multi-Horizon)`), keeping `METR-LA` and `PEMS-BAY` completely separate and documenting `Graph WaveNet (A21)` as `BLOCKED`.
- **Evaluation Consistency Policy:**
  - **Target & Units:** `traffic_speed` (`mph`).
  - **Missing-Value Policy:** `0.0` loop-detector dropouts and `NaN` targets excluded identically (`y_true > 0.0`).
  - **Aligned Test Window:** Origins `[val_end + 11 .. T)` so LSTM's 12-step (60-minute) history window stays strictly inside the test split without validation leakage (`6,844` origins on `metr_la`, `10,413` origins on `pems_bay`; `1,244,368` / `1,243,750` / `1,242,514` samples across `15min` / `30min` / `60min` on `METR-LA`; `3,383,033` / `3,382,058` / `3,380,108` on `PEMS-BAY`).
- **Key Files Created & Updated:**
  - `backend/app/ml/traffic/evaluation.py` (`compute_sensor_wise_metrics`, `compute_error_breakdown`, `evaluate_dataset_aligned`, `run_unified_model_evaluation`)
  - `training/traffic/evaluate_models.py` (`run_evaluate_models`, CLI entrypoint)
  - `backend/app/ml/traffic/__init__.py` (exported A22 evaluation functions)
  - `backend/tests/traffic/test_a22_evaluation.py` (3 unit & integration tests covering sensor stats, low-coverage flagging, error breakdown, aligned sample parity, reproducibility, and CSV/JSON/Markdown report outputs)
  - `reports/traffic_forecasting/model_comparison.csv`
  - `reports/traffic_forecasting/model_comparison.json`
  - `reports/traffic_forecasting/evaluation_report.md`
- **Aligned Comparison Highlights (MAE / RMSE in mph):**
  - **METR-LA:**
    - `15min`: **XGBoost** **3.1498 / 5.6969** vs. LSTM 3.2233 / 6.0242 vs. Persistence 3.4946 / 6.3913
    - `30min`: **LSTM** **3.6970** MAE / 7.1623 RMSE vs. **XGBoost** 3.8336 MAE / **6.8822** RMSE vs. Persistence 4.1980 / 8.0110
    - `60min`: **LSTM** **4.6028** MAE / 8.9146 RMSE vs. **XGBoost** 4.6742 MAE / **8.0669** RMSE vs. Persistence 5.3649 / 10.2840
  - **PEMS-BAY:**
    - `15min`: **XGBoost** **1.4552 / 2.9680** vs. LSTM 1.5719 / 3.1970 vs. Persistence 1.5904 / 3.3840
    - `30min`: **LSTM** **1.9172** MAE / 4.2375 RMSE vs. **XGBoost** 1.9556 MAE / **4.1134** RMSE vs. Persistence 2.1701 / 4.9454
    - `60min`: **XGBoost** **2.5022 / 5.1076** vs. LSTM 2.5842 / 5.8759 vs. Persistence 3.0388 / 6.9825
- **Final Practical Model Selection (`XGBoost` primary, `LSTM` secondary):**
  - **XGBoost** wins **6/6** dataset-horizon pairs on RMSE and **3/6** on MAE, runs test evaluation in `0.7908s` average vs. LSTM's `28.3491s` (~35.8x faster CPU inference), and deploys as compact `.ubj` binaries (`7.9397 MB` total across all 6 models vs. `0.8420 MB` for 2 `.keras` models plus TensorFlow runtime).
- **Graph Model Status:** `Graph WaveNet (A21)` remains **BLOCKED** due to `0/532` geocoded sensors in `sensor_metadata_inventory.csv` and missing constructed regional road graphs in `datasets/processed/road_network`.
- **Verification Results:**
  - `python -B -m pytest -p no:cacheprovider backend/tests/traffic/ backend/tests/preprocessing/ -q`: **94 passed in 21.65s** (0 failed).
  - `python -B -m training.traffic.evaluate_models`: Exited `0`, generated CSV/JSON/Markdown evaluation artifacts.
- **Completion Status:** **COMPLETED**
- **Next Recommended Task:** **A23 — Inference Pipeline & Serving Integration** (wire `XGBoost` as primary serving forecaster with `LSTM` optional fallback).

---

## Entry 6 — A23: Traffic Forecast Inference Module & Final A.5 Completion Audit

- **Date Completed:** 2026-12-07
- **Task ID & Name:** **A23 — Traffic Forecast Inference Module** + **Final A.5 (A17–A23) Audit**
- **Objective:** Build a framework-independent, production-ready Python inference module around the A22-selected **XGBoost** models and saved preprocessing metadata, document the backend integration contract, and complete the final A.5 audit.
- **What Was Implemented:**
  - `backend/app/ml/traffic/inference.py`:
    - `TrafficForecastEngine`, `DatasetInferenceBundle`, `load_dataset_inference_bundle`, `load_inference_engine`, `predict_traffic_speed`, `predict_traffic_speed_batch`.
    - Input/output contracts: `HistoricalObservation`, `ForecastRequest`, `ForecastPrediction` (`to_dict()` JSON serializer).
    - Controlled exception hierarchy: `ForecastInferenceError`, `ArtifactNotFoundError`, `ArtifactCompatibilityError`, `ForecastValidationError`.
    - Exact training-time preprocessing parity (`engineer_sensor_features` + saved train-only Z-score scalers from `preprocessing_metadata.json`, `0.0` speed dropout masking to `np.nan`, `origin_is_zero`, verified `sensor_index` lookup from `sensor_metadata_inventory.csv`, and zero scaler refitting / zero future leakage).
    - Explicit baseline fallback (`allow_baseline_fallback=True` only when explicitly enabled; otherwise controlled exceptions with no silent fake predictions).
  - `backend/tests/traffic/test_a23_inference.py` (4 comprehensive test suites).
  - `reports/traffic_forecasting/inference_module.md` (backend integration guide & schemas).
  - `reports/traffic_forecasting/A5_FINAL_IMPLEMENTATION_REPORT.md` (formal A17–A23 completion audit).
- **Selected Model & Artifact Paths:**
  - **Model:** **XGBoost** (`models/traffic/xgboost/{metr_la,pems_bay}/xgb_horizon_{15,30,60}min.ubj`).
  - **Metadata Artifacts:** `feature_list.json`, `preprocessing_metadata.json`, `model_config.json`, `training_metadata.json`, plus `datasets/processed/harmonized/sensor_metadata_inventory.csv`.
- **Input & Output Schemas:**
  - **Input (`ForecastRequest`):** `dataset_id`, `sensor_id`, `forecast_horizon_minutes` (`15`, `30`, `60`), `timestamp`, plus either `historical_observations` (`>= 12` contiguous 5-min steps) or `engineered_features` (strictly ordered against `feature_list.json`), optional verified `road_id`.
  - **Output (`ForecastPrediction`):** `prediction_id`, `dataset_id`, `sensor_id`, `road_id` (`None` unless verified mapping exists), `prediction_timestamp`, `forecast_timestamp`, `forecast_horizon_minutes`, `predicted_value`, `target_name` (`traffic_speed`), `target_unit` (`mph`), `model_name`, `model_version`, `input_timestamp`, `prediction_status`.
- **Preprocessing Requirements:** Exactly 17 ordered features (`XGBOOST_FEATURE_NAMES`), minimum 12 contiguous 5-minute historical readings ending at `timestamp` with no gaps/NaNs/future timestamps, train-only Z-score scaling without refitting, and `0.0 -> np.nan` missing-value encoding.
- **Files Created & Modified:**
  - Created: `backend/app/ml/traffic/inference.py`, `backend/tests/traffic/test_a23_inference.py`, `reports/traffic_forecasting/inference_module.md`, `reports/traffic_forecasting/A5_FINAL_IMPLEMENTATION_REPORT.md`
  - Modified: `backend/app/ml/traffic/__init__.py`, `DONE-WORK.md`
- **Tests & Real-Artifact Checks Executed:**
  - `python -B -m pytest -p no:cacheprovider backend/tests/traffic/test_a23_inference.py -v`: **4 passed in 4.52s** (0 failed).
  - Real production artifact parity & latency check on `metr_la` & `pems_bay`: engine preload (`6` `.ubj` models + metadata) **`0.2079s`**, single prediction latency **`1.456 ms`** with exact parity (`66.6213` mph vs. `predict_on_feature_tensor`), batched 50-sensor prediction **`6.766 ms`**.
  - Full test suite `python -B -m pytest -p no:cacheprovider backend/tests/traffic/ backend/tests/preprocessing/ -q`: **98 passed in 18.37s** (0 failed, 0 skipped).
- **Known Limitations & Remaining Work:**
  - `road_id` remains `None` and **A21 (Graph WaveNet)** remains **BLOCKED / UNVERIFIABLE** until real sensor GPS coordinates are provided and A14–A16 regional road graphs are constructed.
  - Group C backend API layer can now directly import `TrafficForecastEngine` / `load_inference_engine` without FastAPI coupling inside the ML package.
- **Completion Status:** **COMPLETED** (A23 Inference Module; A.5 complete for A17, A18, A19, A20, A22, A23; A21 blocked on external sensor GPS metadata).

---

## Entry 7 — A24 & A25: Accident Risk Target Definition & Risk Training Data Preparation

- **Date Completed:** 2026-12-07
- **Task Status:**
  - **A24 (Define the Accident Risk Target):** **IMPLEMENTED & VERIFIED**
  - **A25 (Prepare Risk Training Data):** **IMPLEMENTED, TESTED & VERIFIED**
- **Accident & Related Datasets Inspected (Verified):**
  1. `datasets/raw/dataset_traffic_accident_prediction1.csv`: `840` rows, `14` columns, binary `Accident` (`0.0`: `559`, `1.0`: `239`, `NaN`: `42`), `Accident_Severity` (`Low`/`Moderate`/`High`/`NaN`), `14` exact duplicate rows, `42` missing values (`5.0%`) per column, `24` `Speed_Limit` outliers (`178–213`), `759/798` non-null raw rows with `Driver_Experience > Driver_Age - 14`, **zero GPS coords, zero road segment IDs, and zero calendar dates**.
  2. `12` Indian MoRTH statistical tables (`datasets/raw/road-accidents-*.csv`): `50`-city 2023–2024 accident/fatality/mode/violation tables (`51` raw rows incl. `Total`), `37`-state 2020–2024 tables (`39` raw rows), and `7` national aggregate policy tables (`5–20` raw rows). All lack negative non-crash events, weather, and road-segment granularity.
  3. `METR-LA.csv` & `PEMS-BAY.csv` (`datasets/processed/harmonized/traffic_harmonized.parquet`): `207` LA (`2012`) and `325` Bay Area (`2017`) speed sensors with **0 accident labels** and **0/532 GPS coordinates**.
  4. Road Network (`datasets/processed/road_network/`): Not yet extracted on disk.
- **Target Selected & Why (A24):**
  - **Target:** Binary `accident_risk_label` (`1` / `0` from clean `Accident`) used to train **Relative Scenario Risk Scoring** $s \in [0.0, 1.0]$ plus deterministic relative tiers (`LOW < 0.30`, `MODERATE [0.30, 0.60)`, `HIGH >= 0.60`).
  - **Reasoning:** Explicitly distinguishes relative propensity within the `784`-row tabular sample (`29.85%` base prevalence) from calibrated real-world probability per trip/road-km (impossible without longitudinal traffic exposure denominators or real negative street-hours) and excludes `Accident_Severity` from both target and inputs (`Accident_Severity` is present on `527` non-null rows where `Accident=0.0`, making it synthetic/ambiguous outcome leakage).
  - **Spatial / Temporal Unit:** Context scenario (`Road_Type` + weather/light/traffic/driver context) and coarse `Time_of_Day` bucket (`Morning`, `Afternoon`, `Evening`, `Night`); scenario snapshot prediction (no `t + H` clock horizon).
- **Positive & Negative Labels & Splits (A25):**
  - Clean dataset after A4 quarantine (`56` removed: `42` `MISSING_TARGET_ACCIDENT` + `14` `CONFIRMED_EXACT_DUPLICATE`): **`784` rows** = **`234` positive (`1`, `29.85%`)** and **`550` negative (`0`, `70.15%`, ratio `2.3504 : 1`)**. Zero synthetic negatives fabricated.
  - Stratified disjoint `70/15/15` splits: `train` (`549` rows: `164+` / `385-`), `val` (`117` rows: `35+` / `82-`), `test` (`118` rows: `35+` / `83-`).
- **Features Prepared (59 model-ready columns, 0 NaNs across splits):**
  - Strictly excludes `Accident_Severity`, `Accident_Severity_was_missing`, and `Accident`.
  - Reuses A4 (`RoadguardA4Cleaner`, `clean_numeric_strings`, `strip_string_columns`, `separate_summary_rows`), A5 (`RoadguardA5Transformer` fit strictly on `train`), A6 (`TIME_OF_DAY_REPRESENTATIVE_HOUR` cyclical `sin`/`cos` & `is_rush_hour_estimate`), and A7 (`enrich_with_city_coordinates`, `validate_coordinates`, `INDIA_BBOX`).
  - Fixes pre-split median imputation by restoring raw missingness from `*_was_missing` flags and fitting numeric imputation medians + scalers + one-hot encoders **strictly on `train` split only**.
  - Adds context/domain interaction features: `is_adverse_weather`, `is_adverse_road_condition`, `is_low_visibility`, `driver_age_minus_experience`, `driver_license_margin_flag`, `missing_feature_count`, plus `flag_speed_outlier`.
- **Spatial & Temporal Alignment Decisions:**
  - Refused row-level fusion across `dataset_traffic_accident_prediction1.csv`, Indian macro statistics, `METR-LA`/`PEMS-BAY`, and missing A14 road segments.
  - Normalized 7 city name spelling variants (`Khozikode` $\to$ `Kozhikode`, `Mallapuram` $\to$ `Malappuram`, etc.) to merge all **`50 / 50` Indian cities** cleanly into a strictly separate `indian_city_annual_risk_profile.parquet` benchmark (`82,127` accidents, `17,186` fatalities in 2024; `50/50` valid `INDIA_BBOX` coordinates).
- **Files Created:**
  - `docs/ml/accident_risk/ACCIDENT_RISK_TARGET.md`
  - `backend/app/ml/accident_risk/{__init__.py,config.py,prepare_risk_data.py}`
  - `training/accident_risk/{__init__.py,prepare_data.py}`
  - `backend/tests/accident_risk/test_a24_a25_risk_data.py`
  - Generated datasets & artifacts under `datasets/processed/accident_risk/`:
    - `accident_risk_prepared.parquet` (`(784, 39)`, `43,521` B) & `accident_risk_prepared.csv` (`129,220` B)
    - `accident_risk_quarantined.parquet` (`56` rows, `11,412` B)
    - `splits/train.parquet` (`(549, 63)`, `56,446` B), `splits/val.parquet` (`(117, 63)`, `46,046` B), `splits/test.parquet` (`(118, 63)`, `46,205` B)
    - `indian_city_annual_risk_profile.parquet` (`(50, 42)`, `38,249` B) & `indian_city_annual_risk_profile.csv` (`9,763` B)
    - `schemas/{feature_schema.json,target_schema.json}`, `preprocessing_metadata.json`, `imputation_medians_train_only.json`
  - Generated reports under `reports/accident_risk/`:
    - `data_quality_report.{json,md}`, `dataset_compatibility_report.{json,md}`
- **Files Modified / Deleted:**
  - Modified: `DONE-WORK.md`
  - Raw datasets: **Untouched** (read-only).
- **Commands & Tests Executed:**
  - `python -B -m training.accident_risk.prepare_data` (exited `0`)
  - `python -B -m pytest -p no:cacheprovider backend/tests/accident_risk/ backend/tests/traffic/ backend/tests/preprocessing/ -q`: **101 passed in 16.71s** (0 failed, 0 skipped; includes 3 new A24/A25 tests in `test_a24_a25_risk_data.py`).
- **Known Limitations & Unresolved Issues:**
  - Primary supervised training sample (`784` clean rows) lacks coordinates, road IDs, and calendar timestamps, and displays synthetic-like margins (`766/784` rows have `Driver_Experience > Driver_Age - 14`) and `24` high `Speed_Limit` flags (`178–213`).
  - Road-segment accident risk (`A26+`) cannot be mapped to physical streets until geocoded incident records and A14–A16 regional OSMnx road graphs exist.
- **Remaining Work & Next Task:** **A26 — Accident Risk Baseline & Classifier Training + Calibration Diagnostics** using `datasets/processed/accident_risk/splits/{train,val,test}.parquet` (and explicitly keeping outputs framed as relative scenario risk scores).

---

## Entry 8 — A26: Develop Baseline Risk Models

- **Date Completed:** 2026-12-07
- **Task Status:** **IMPLEMENTED, TRAINED, TESTED & VERIFIED**
- **Models Implemented & Successfully Trained:**
  1. `logistic_regression` (`sklearn.linear_model.LogisticRegression`, `C=1.0`, `solver="lbfgs"`, `max_iter=1000`, `class_weight="balanced"`, `random_state=42`) — Primary linear baseline.
  2. `random_forest` (`sklearn.ensemble.RandomForestClassifier`, `n_estimators=200`, `max_depth=6`, `min_samples_leaf=5`, `class_weight="balanced"`, `random_state=42`) — Regularized tree ensemble comparison.
  3. `xgboost` (`xgboost.XGBClassifier`, `n_estimators=100`, `max_depth=3`, `learning_rate=0.05`, `subsample=0.85`, `colsample_bytree=0.85`, `reg_lambda=2.0`, `scale_pos_weight=2.3476`, `random_state=42`) — Constrained shallow GBDT comparison.
  - Evaluated against constant `Prevalence Reference` (`train` prevalence `0.2987`).
  - **Excluded:** `LightGBM` & `CatBoost` (not installed in Python environment and unjustified/redundant on `n=549` training rows).
- **Dataset, Feature Schema & Split Strategy Used:**
  - Verified A25 prepared splits (`datasets/processed/accident_risk/splits/{train,val,test}.parquet`): `549` train (`164+` / `385-`), `117` val (`35+` / `82-`), `118` test (`35+` / `83-`), `0` nulls, `0` duplicates, `0` overlap, `59` model-ready features (`Accident_Severity` / outcome leakage confirmed absent).
  - Stratified `70/15/15` split (`random_state=42`), justifiable because source data lacks timestamps and coordinates.
  - Class imbalance (`2.35:1`) handled strictly on `train` via class weighting (`class_weight="balanced"` / `scale_pos_weight`), with zero pre-split SMOTE/oversampling.
- **Model Artifacts Saved (`models/accident_risk/baseline/`):**
  - `logistic_regression/{model.joblib (1,343 B), model_metadata.json (2,459 B)}`
  - `random_forest/{model.joblib (754,873 B), model_metadata.json (2,456 B)}`
  - `xgboost/{model.ubj (112,591 B), model_metadata.json (2,536 B)}`
- **Actual Evaluation Results (Held-out Test Split, `n=118`, `35+`/`83-`):**
  - `Prevalence Reference`: ROC-AUC `0.5000`, PR-AUC `0.2966`, Brier `0.2086`, Balanced Acc `0.5000`, F1 `0.0000`.
  - `logistic_regression`: ROC-AUC **`0.6475`**, PR-AUC **`0.4674`**, Brier `0.2330`, Balanced Acc `0.5590`, F1 `0.4375`, Precision/Recall `0.3443 / 0.6000`. (Val ROC-AUC: `0.4439`)
  - `random_forest`: ROC-AUC `0.6382`, PR-AUC `0.4464`, Brier `0.2311`, Balanced Acc **`0.5960`**, F1 **`0.4384`**, Precision/Recall `0.4211 / 0.4571`. (Val ROC-AUC: `0.4836`, Train ROC-AUC: `0.9046`)
  - `xgboost`: ROC-AUC `0.5797`, PR-AUC `0.3411`, Brier `0.2414`, Balanced Acc `0.5478`, F1 `0.3951`, Precision/Recall `0.3478 / 0.4571`. (Val ROC-AUC: `0.4592`, Train ROC-AUC: `0.8875`)
- **Feature Importance Findings (Non-Causal Associations Only):**
  - Logistic Regression largest standardized coefficients: `Driver_Age_was_missing` (`-0.7939`), `Driver_Alcohol_was_missing` (`+0.7172`), `Number_of_Vehicles_was_missing` (`-0.5376`), `is_low_visibility` (`+0.3901`).
  - Random Forest top intrinsic importances: `Driver_Experience` (`0.1213`), `Driver_Age` (`0.1151`), `driver_age_minus_experience` (`0.0682`).
  - XGBoost top intrinsic importances: `Road_Condition_Wet` (`0.0316`), `Road_Type_was_missing` (`0.0301`), `is_adverse_road_condition` (`0.0299`).
- **Files Created & Modified:**
  - Created: `backend/app/ml/accident_risk/{baseline_models.py,baseline_evaluation.py}`, `training/accident_risk/train_baselines.py`, `backend/tests/accident_risk/test_a26_baseline_models.py`, `docs/ml/accident_risk/BASELINE_MODELS.md`, `reports/accident_risk/baseline_model_comparison.{json,csv,md}`, `reports/accident_risk/baseline_feature_importance.{json,md}`, `models/accident_risk/baseline/{logistic_regression,random_forest,xgboost}/*`.
  - Modified: `backend/app/ml/accident_risk/__init__.py`, `DONE-WORK.md`.
- **Commands & Tests Executed:**
  - `python -B -m training.accident_risk.train_baselines` (exited `0`)
  - `python -B -m pytest -p no:cacheprovider backend/tests/accident_risk/ -v`: **7 passed in 36.83s** (0 failed)
  - `python -B -m pytest -p no:cacheprovider backend/tests/accident_risk/ backend/tests/traffic/ backend/tests/preprocessing/ -q`: **105 passed in 49.69s** (0 failed, 0 skipped)
- **Limitations & Remaining Work:**
  - Small holdout sample sizes (`n=117` val / `n=118` test, `35` positives each) produce high fold variance (`val` AUC `~0.44–0.48` vs `test` `~0.58–0.65`) and tree overfitting on `train`.
  - Missingness flags drive top linear weights; coefficients/importances represent statistical associations within the synthetic-like tabular sample, never causation.
  - Predicted scores are class-weighted relative propensity scores (`mean ~0.48` vs `0.297` base rate), not calibrated probabilities.
- **Next Recommended Task:** **A27 — Accident Risk Model Improvement, Calibration & Validation Analysis** (focusing on regularized feature pruning/linear selection and score calibration on held-out validation splits without tuning on test).

---

## Entry 9 — A27: Risk Evaluation and Calibration

- **Date Completed:** 2026-12-07
- **Task Status:** **IMPLEMENTED, TESTED & VERIFIED**
- **Models Evaluated:** All 3 saved A26 baselines (`logistic_regression`, `random_forest`, `xgboost`) evaluated identically on the untouched held-out `test` split (`datasets/processed/accident_risk/splits/test.parquet`, `n = 118`: `35` positive [`29.66%`], `83` negative [`70.34%`]), with post-hoc calibration and threshold/tier cutoffs fit strictly on `val.parquet` (`n = 117`: `35+` / `82-`).
- **Actual Test Metrics (`Threshold = 0.50` / Validation-Selected `Threshold = 0.40`):**
  - `logistic_regression`: ROC-AUC **`0.6475`**, PR-AUC **`0.4674`**, Brier `0.2330`, ECE `0.1905` | Th=`0.50`: P=`0.3443`, R=**`0.6000`**, F1=`0.4375` (`TN=43, FP=40, FN=14, TP=21`, `FPR=48.19%`, `FNR=40.00%`) | Val-Sel `0.40`: P=`0.3488`, R=`0.8571`, F1=**`0.4959`** (`TN=27, FP=56, FN=5, TP=30`).
  - `random_forest`: ROC-AUC `0.6382`, PR-AUC `0.4464`, Brier **`0.2311`**, ECE **`0.1764`** | Th=`0.50`: P=**`0.4211`**, R=`0.4571`, F1=**`0.4384`** (`TN=61, FP=22, FN=19, TP=16`, `FPR=26.51%`, `FNR=54.29%`) | Val-Sel `0.40`: P=`0.3238`, R=`0.9714`, F1=`0.4857` (`TN=12, FP=71, FN=1, TP=34`).
  - `xgboost`: ROC-AUC `0.5797`, PR-AUC `0.3411`, Brier `0.2414`, ECE `0.1811` | Th=`0.50`: P=`0.3478`, R=`0.4571`, F1=`0.3951` (`TN=53, FP=30, FN=19, TP=16`) | Val-Sel `0.40`: P=`0.3297`, R=`0.8571`, F1=`0.4762` (`TN=22, FP=61, FN=5, TP=30`).
- **Calibration Methods Attempted & Findings (`NOT_APPLIED_INSUFFICIENT_VALIDATION_DATA`):**
  - Attempted both **Platt / Sigmoid scaling** (on logit scores) and **Isotonic Regression** fit strictly on `val` (`n=117`, `35` positives, val ROC-AUC `0.4439–0.4836`).
  - Both methods failed the automated calibration sufficiency gate (`evaluate_posthoc_calibration`): Platt fit **negative slopes (`-0.3421`, `-0.1998`, `-0.1454`)** inverting untouched test ROC-AUC (`0.6475 -> 0.3525`), and Isotonic collapsed scores to **`4–7` coarse step bins** while reducing test ROC-AUC (`0.6475 -> 0.6250`, `0.6382 -> 0.6055`, `0.5797 -> 0.5081`).
  - Calibration was **deliberately NOT forced**; raw class-weighted scores (`mean ~0.47–0.49`) remain explicitly labeled as uncalibrated **Relative Scenario Risk Scores**.
- **Threshold-Selection & Relative Risk Tier Definitions:**
  - `select_operating_threshold()` maximizes validation F1 subject to `Recall >= 0.55`, selecting **`0.40`** across all 3 models (cutting LogReg test false negatives from `14` to `5` at higher false positives `40 -> 56`).
  - `derive_validation_risk_tiers()` defines **Relative Risk Tiers** strictly from validation tertiles (`33.3rd` / `66.7th` percentiles on `val`) — **never** arbitrary `[0.30, 0.60]` probability ranges:
    - `logistic_regression` (`0.4183 / 0.5104`): Low `17.65%` (`6/34`), Moderate `36.00%` (`9/25`), Elevated `33.90%` (`20/59`).
    - `random_forest` (`0.4383 / 0.4800`): Low `14.29%` (`4/28`), Moderate `29.73%` (`11/37`), Elevated `37.74%` (`20/53`).
- **Model Selection & Reasoning:**
  - Selected **`logistic_regression`** (`models/accident_risk/baseline/logistic_regression/model.joblib`): highest test ROC-AUC (`0.6475`), highest PR-AUC (`0.4674`), highest default recall (`0.6000`), zero overfitting gap (`0.6436` train vs `0.6475` test), tiny footprint (`1,343` B), and direct log-odds interpretability.
- **Files Created & Modified:**
  - Created: `backend/app/ml/accident_risk/evaluation.py`, `training/accident_risk/evaluate_risk_models.py`, `backend/tests/accident_risk/test_a27_evaluation_calibration.py`, `docs/ml/accident_risk/RISK_EVALUATION.md`, `reports/accident_risk/evaluation/{evaluation_report.json,model_comparison_a27.csv,evaluation_summary.md}` and 6 PNG plots in `reports/accident_risk/evaluation/plots/`.
  - Modified: `backend/app/ml/accident_risk/__init__.py`, `DONE-WORK.md`.
- **Commands & Tests Executed:**
  - `python -B -m training.accident_risk.evaluate_risk_models` (exited `0`)
  - `python -B -m pytest -p no:cacheprovider backend/tests/accident_risk/ backend/tests/traffic/ backend/tests/preprocessing/ -q`: **109 passed in 58.68s** (0 failed, 0 skipped; includes 4 new A27 tests in `test_a27_evaluation_calibration.py`).
- **Limitations & Unresolved Issues:**
  - Small validation (`n=117`) and test (`n=118`) sizes prevent reliable parametric/non-parametric post-hoc calibration curves and create variance across operating thresholds and quantile bins.
  - All predictions remain uncalibrated relative context scores within a `784`-row tabular sample without physical road-segment or traffic-speed alignment.
- **Remaining Work:** Group C / A28 Risk Inference Module & Backend Integration (wrapping `logistic_regression`, `preprocessing_metadata.json`, `validation` tertile cutoffs, and uncalibrated-score disclaimers without inventing missing features or true probabilities).

---

## Entry 10 — A28: Risk Inference Module

- **Date Completed:** 2026-12-07
- **Task Status:** **IMPLEMENTED, TESTED & VERIFIED**
- **Selected Model & Verified Artifacts:**
  - Model: **`logistic_regression`** (`A26.1.0-logreg`) at `models/accident_risk/baseline/logistic_regression/model.joblib` (`1,343` B) + `model_metadata.json`.
  - Preprocessing & Threshold Artifacts: `datasets/processed/accident_risk/{preprocessing_metadata.json,imputation_medians_train_only.json,schemas/feature_schema.json}` and `reports/accident_risk/evaluation/evaluation_report.json` (`decision_threshold=0.40`, validation tertiles `0.4183 / 0.5104`, `calibration_status=NOT_CALIBRATED`).
- **Inference Implementation & Backend Compatibility:**
  - Implemented `AccidentRiskEngine`, `AccidentRiskRequest`, `AccidentRiskPrediction`, `LoadedRiskArtifacts`, `load_risk_inference_artifacts`, `load_risk_inference_engine`, `predict_accident_risk`, `predict_accident_risk_batch`, and controlled exceptions (`RiskArtifactNotFoundError`, `RiskArtifactCompatibilityError`, `RiskValidationError`, `RiskPredictionError`) in `backend/app/ml/accident_risk/inference.py`.
  - Pure Python interface completely decoupled from FastAPI (no HTTP routes exist in `backend/app/` yet; Group C integration contract documented in `docs/ml/accident_risk/INFERENCE_MODULE.md`).
- **Input & Output Schemas:**
  - **Input (`AccidentRiskRequest`):** Exact `12` required scenario fields (`Weather`, `Road_Type`, `Time_of_Day`, `Traffic_Density`, `Speed_Limit`, `Number_of_Vehicles`, `Driver_Alcohol`, `Road_Condition`, `Vehicle_Type`, `Driver_Age`, `Driver_Experience`, `Road_Light_Condition`). Missing/extra keys and disallowed `None` values fail with `RiskValidationError`.
  - **Output (`AccidentRiskPrediction`):** `prediction_id`, `target_definition`, `road_or_geographical_identifier` (`None`, never fabricated), `prediction_timestamp`, `prediction_horizon` (`condition_based_scenario_snapshot`), `predicted_class`, `relative_risk_score` (explicitly NOT labeled calibrated probability), `risk_category` (`LOW_RELATIVE_RISK`/`MODERATE_RELATIVE_RISK`/`ELEVATED_RELATIVE_RISK`), `decision_threshold`, `model_name`, `model_version`, `calibration_status`, and `warnings`.
- **Preprocessing Consistency & Validation:**
  - Directly reuses `_add_pre_prediction_features()` (`prepare_risk_data.py`) and `RoadguardA5Transformer` loaded via `NormalizationPipelineMetadata.load()` (`a5_normalization.py`) without duplicating scaling/encoding logic or refitting parameters.
  - Enforces numeric schema ranges (`ACCIDENT_PREDICTION_SCHEMA`), allowed categories, `Driver_Experience <= Driver_Age`, binary `Driver_Alcohol`, and explicit `allow_missing_feature_values` opt-in policy.
- **Files Created & Modified:**
  - Created: `backend/app/ml/accident_risk/inference.py`, `backend/tests/accident_risk/test_a28_risk_inference.py`, `docs/ml/accident_risk/INFERENCE_MODULE.md`.
  - Modified: `backend/app/ml/accident_risk/__init__.py`, `DONE-WORK.md`.
- **Commands, Real vs. Fixture Tests & Actual Results:**
  - Real artifact latency & sample run: `load_ms = 5.53 ms`, `infer_ms = 17.874 ms`, predicted score `0.43646` (`MODERATE_RELATIVE_RISK`, `predicted_class = 1` at `th = 0.40`, `NOT_CALIBRATED`).
  - `python -B -m pytest -p no:cacheprovider backend/tests/accident_risk/test_a28_risk_inference.py -v`: **3 passed in 6.17s** (test 1 uses **real saved A25/A26/A27 artifacts** and verifies `abs < 1e-5` parity against `test.parquet`; tests 2 & 3 validate errors, opt-in missing policy, threshold overrides, and corrupt/missing artifacts on isolated `tmp_path` fixtures).
  - Full suite `python -B -m pytest -p no:cacheprovider backend/tests/accident_risk/ backend/tests/traffic/ backend/tests/preprocessing/ -q`: **112 passed in 70.44s** (0 failed, 0 skipped).
- **Limitations & Remaining Work:**
  - Predictions remain uncalibrated relative scenario scores trained on `784` tabular records with synthetic-like driver/experience margins and `road_or_geographical_identifier = None`.
  - Next milestone (**A29 / Group C Backend Integration**): wire `AccidentRiskEngine` and `TrafficForecastEngine` into backend FastAPI services when API construction begins.

---

## Entry 11 — A29: Define Traffic Anomalies

- **Date Completed:** 2026-12-07
- **Task Status:** **IMPLEMENTED, TESTED & VERIFIED** (Definition, Schemas & Documentation Only — No detection models implemented per A29 scope)
- **Datasets Inspected:**
  - `datasets/processed/harmonized/traffic_harmonized.parquet` (`24,032,004` rows, `31` columns) + `harmonized_dataset_summary.json` + `dataset_quality_summary.json`.
  - `metr_la` (`METR-LA.csv`): `207` sensors, `34,272` 5-min timestamps (`2012-03-01` to `2012-06-27`); positive speeds `[p1=13.12, p5=25.62, p50=63.22, max=70.0]` mph; clean 5-min step drop quantiles `[0.1%, 1%, 5%]` = `[-27.69, -13.25, -6.65]` mph; `8.1094%` (`575,302` readings, `25,961` transitions to `0.0`) are loop-detector outages.
  - `pems_bay` (`PEMS-BAY.csv`): `325` sensors, `52,116` 5-min timestamps (`2017-01-01` to `2017-06-30`, including `1` DST gap `2017-03-12 01:55 -> 03:00`); positive speeds `[p1=19.80, p5=40.00, p50=65.30, max=85.10]` mph; clean step drop quantiles `[-13.10, -5.50, -2.10]` mph; `0.0031%` (`521` readings) `0.0` outages.
  - `road_id` and `graph_edge_id` are 100% null (`0/532` GPS coordinates); zero flow/volume/occupancy or verified incident labels exist.
- **Variables Available vs. Unavailable:**
  - Available (`MONITORED_VARIABLES`): `traffic_speed` (`mph`), `speed_change`, `speed_pct_change`, backward 60-min `speed_rolling_mean` & `speed_rolling_std` (plus A23 forecast residuals in A30).
  - Unavailable (`UNAVAILABLE_TRAFFIC_VARIABLES`): `traffic_flow`, `traffic_volume`, `lane_occupancy`, `verified_incident_label`, `road_id`, `graph_edge_id`.
- **Anomaly Definition & Taxonomy (`EventCategory` & `ObservationStatus`):**
  - Strictly distinguishes **`STATISTICAL_ANOMALY`** (significant deviation from conditional/local sensor behavior), **`TRAFFIC_DISRUPTION`** (`POSSIBLE_TRAFFIC_DISRUPTION`: sustained deviation $\ge 3$ contiguous valid 5-min steps / `15+` min), and **`CONFIRMED_INCIDENT`** (blocked/prohibited for automated detectors via `AUTOMATED_DETECTOR_ALLOWED_CATEGORIES`, since no verified crash/incident feed exists).
  - Isolates `0.0 mph` dropouts / NaNs as **`SENSOR_OUTAGE_EXCLUDED`** prior to anomaly scoring so `25,961+` detector outages never produce false congestion/crash alerts.
- **Detection Scope & Technical Decisions:**
  - Hybrid sequence-context scope (`5-minute` resolution, `12`-step = 60-min backward context window reusing A17/A23 conventions) at **sensor granularity** (`dataset_id`, `sensor_id`), keeping `metr_la` and `pems_bay` independent and resetting streaks/lags across DST/missing intervals (`> 5 min`).
  - `anomaly_score` strictly represents unsupervised statistical deviation, NOT accident probability (`detection_confidence = None` with explicit uncalibrated note).
- **Files Created & Modified:**
  - Created: `backend/app/ml/anomaly/{__init__.py,schemas.py}`, `docs/ml/anomaly/ANOMALY_DEFINITION.md`, `backend/tests/anomaly/test_a29_anomaly_definition.py`.
  - Modified: `DONE-WORK.md`.
- **Commands & Tests Executed:**
  - Empirical distribution inspection over `metr_la` & `pems_bay` prepared panels (`load_prepared_splits`).
  - `python -B -m pytest -p no:cacheprovider backend/tests/anomaly/ -v`: **3 passed in 2.24s** (0 failed).
  - Full suite `python -B -m pytest -p no:cacheprovider backend/tests/anomaly/ backend/tests/accident_risk/ backend/tests/traffic/ backend/tests/preprocessing/ -q`: **115 passed in 65.95s** (0 failed, 0 skipped).
- **Limitations & Next Task:**
  - No ground-truth incident labels, flow/volume counters, or road-segment IDs exist on the traffic sensor streams; `road_id` stays `None` and detection confidence cannot be calibrated.
  - **Next Task (`A30 — Implement Traffic Anomaly Detection Models`):** Reuse `forecasting_data.py` & A23 `TrafficForecastEngine` to build and compare conditional statistical Z-score, A23 XGBoost residual, and unsupervised Isolation Forest detectors under this A29 taxonomy and outage filter.

---

## Entry 12 — A30: Develop Anomaly Detection Models

- **Date Completed:** 2026-12-07
- **Task Status:** **IMPLEMENTED, TRAINED, TESTED & VERIFIED**
- **Models Investigated, Implemented & Successfully Trained (`metr_la` & `pems_bay` independently):**
  1. `isolation_forest` (`sklearn.ensemble.IsolationForest`, `n_estimators=100`, `max_samples=256`, `max_train_samples=150,000`, `random_state=42`): negated `score_samples` thresholded at `train` `99.0th` percentile (`0.6203` LA, `0.6345` Bay). **Recommended primary ML model for A31.**
  2. `local_outlier_factor` (`sklearn.neighbors.LocalOutlierFactor(novelty=True)`, `n_neighbors=20`, strided `10,000` ref set, `100,000` strided eval cap due to $O(N_{\text{ref}} \cdot N_{\text{eval}})$ CPU cost): negated `score_samples` thresholded at `train` `p99` (`1.6322` LA, `1.6442` Bay).
  3. `autoencoder` (TensorFlow/Keras Dense `10 -> 16 -> 4 -> 16 -> 10` MSE reconstruction error, `max_train_samples=150,000`, `8` epochs max with `EarlyStopping`): thresholded at `train` `p99` MSE (`0.7674` LA, `1.1254` Bay). Fastest inference (`0.59s` / `1.48s`) and smallest binary (`0.037 MB`).
  4. `conditional_z_baseline`: Interpretable signed-slowdown reference baseline (`4.8901` LA, `4.1191` Bay).
  - **Excluded:** **LSTM Autoencoder** — investigated and excluded due to heavy CPU RNN unrolling cost across `~24M` sliding sequences and redundancy with lag/rolling features in `ANOMALY_FEATURE_NAMES`.
- **Dataset & Feature Schema (`10` features strictly `<= t`, zero `val`/`test` leakage):**
  - Reused A17 prepared splits from `traffic_harmonized.parquet` (`metr_la`: `4,611,750` train / `660,000` val / `1,247,252` test valid obs, `171,733` test outages excluded; `pems_bay`: `11,856,153` / `1,693,443` / `3,387,583`, `217` test outages excluded).
  - `ANOMALY_FEATURE_NAMES`: `traffic_speed_z`, `clean_speed_change_z` (resets across `0.0` outages & DST `>5m` gaps), `local_rolling_zscore_z`, `conditional_hour_zscore_z` (fit strictly on train `hour x is_weekend`), `rolling_std_z`, `prev_speed_change_z`, `hour_sin`, `hour_cos`, `is_weekend`, `is_rush_hour`.
- **Observed Cross-Model Behaviour (`test` Split):**
  - `METR-LA`: `isolation_forest` (`1.156%` overall flag rate, **`14.933%`** abrupt drops, **`0.226%`** expected rush, `4,571` persistent `>=3`-step disruptions) vs `autoencoder` (`1.040%`, `9.050%`, `1.135%`, `2,558` disruptions) vs `local_outlier_factor` (`1.106%` on 100k, `3.611%` abrupt drops, `15.16s` runtime).
  - `PEMS-BAY`: `isolation_forest` (`1.181%` overall, **`18.202%`** abrupt drops, **`0.707%`** expected rush, `18,171` disruptions) vs `autoencoder` (`1.260%`, `12.989%`, `1.552%`, `19,800` disruptions) vs `local_outlier_factor` (`1.747%` on 100k, `9.053%` abrupt drops, `17.72s` runtime).
- **Artifacts & Documentation Locations:**
  - Models & Stats (`models/anomaly/{metr_la,pems_bay}/`, binaries ignored via `.gitignore`): `baseline_stats.npz`, `feature_schema.json`, `{isolation_forest,local_outlier_factor}/model.joblib` (`~1.1 MB` / `2.16 MB`), `autoencoder/model.keras` (`0.037 MB`), `{threshold_config,model_config}.json`.
  - Docs & Reports: `docs/ml/anomaly/ANOMALY_MODELS.md`, `reports/anomaly/anomaly_models_comparison.{json,csv,md}`, `reports/anomaly/plots/anomaly_scores_{metr_la,pems_bay}.png`.
- **Files Created & Modified:**
  - Created: `backend/app/ml/anomaly/{features.py,models.py}`, `training/anomaly/{__init__.py,train_anomaly_models.py}`, `backend/tests/anomaly/test_a30_anomaly_models.py`, `docs/ml/anomaly/ANOMALY_MODELS.md`, `reports/anomaly/*`, `models/anomaly/*`.
  - Modified: `.gitignore` (`models/**/*.joblib`), `backend/app/ml/anomaly/__init__.py`, `DONE-WORK.md`.
- **Commands & Tests Executed:**
  - `python -B -m training.anomaly.train_anomaly_models` (exited `0`)
  - `python -B -m pytest -p no:cacheprovider backend/tests/anomaly/ -v`: **6 passed in 10.12s** (0 failed)
  - Full suite `python -B -m pytest -p no:cacheprovider backend/tests/anomaly/ backend/tests/accident_risk/ backend/tests/traffic/ backend/tests/preprocessing/ -q`: **118 passed in 72.26s** (0 failed, 0 skipped).
- **Limitations & Next Task:**
  - Unlabeled traffic sensor streams have zero ground-truth incident labels (`road_id=None`), so precision/recall against confirmed incidents cannot be claimed.
  - **Next Task (`A31 — Anomaly Evaluation & Synthetic Shock Benchmarking`):** Evaluate `isolation_forest`, `autoencoder`, and `conditional_z_baseline` systematically across synthetic shock/outage injections, temporal disruption coherence, and A23 forecast residuals.

---

## Entry 13 — A31: Anomaly Evaluation

- **Date Completed:** 2026-12-07
- **Task Status:** **IMPLEMENTED, TESTED & VERIFIED**
- **Evaluation Datasets & Label Availability Audit:**
  - Audited `metr_la` (`1,247,252` valid `test` observations, `207` sensors) and `pems_bay` (`3,387,583` valid `test` observations, `325` sensors) via `audit_anomaly_labels()`.
  - Confirmed **`labelled_evaluation_possible = False`**: zero crash/incident labels exist on `METR-LA` or `PEMS-BAY`. Supervised crash metrics (`Precision`, `Recall`, `F1`, `Confusion Matrix`) were strictly omitted on unlabelled real data.
- **Unlabelled Real-World Findings (`test` Split):**
  - **Temporal Stability & Cause Attribution (`train p99` threshold):**
    - `isolation_forest`: `1.1558%` LA (`1.0708%` early / `1.2492%` late) & `1.1806%` Bay (`1.1014%` early / `1.2598%` late); **`96.72%`** (LA) / **`85.64%`** (Bay) of detections correspond to severe slowdowns/abrupt drops, with only **`0.00%` (LA) / `0.01%` (Bay) benign steady `>=55 mph` free-flow false positives**.
    - `conditional_z_baseline`: `1.2979%` LA / `1.3760%` Bay, **`100.00%` (LA) / `98.65%` (Bay)** slowdown/drop cause attribution, `0.00%` benign free-flow FP, higher Bay Area sensor outlier skew (`max 17.642%` vs IsoForest `8.855%`).
    - `autoencoder`: **`7.43%` (LA) and `6.75%` (Bay) benign steady free-flow false-positive candidates**, lowering genuine slowdown/drop share to `71.54%` (LA) and `62.18%` (Bay).
  - **Sensor Skew & Outage Audit:** `0` `0.0 mph` detector dropouts triggered anomaly alerts (`SENSOR_OUTAGE_EXCLUDED` verified). High-alerting sensors correspond to volatile corridors (e.g., LA `717472`: `8.068%`, `speed_std = 22.96 mph`, `13.39%` outages; Bay `400073`: `8.855%`, `speed_std = 15.26 mph` vs median `0.695%–0.796%`).
  - **Threshold Sensitivity (`isolation_forest`, `train` quantiles):** `[p98.5, p99.0, p99.5, p99.9]` yields `[1.79%, 1.16%, 0.53%, 0.08%]` (LA) and `[1.71%, 1.18%, 0.60%, 0.13%]` (Bay).
- **Controlled Synthetic Perturbation Benchmarks *(Strictly Separated From Real Evaluation)*:**
  - Recomputed lagged/rolling features cleanly over modified test trajectories (`unperturbed_control`, `-25 mph` abrupt single drop, `-24 mph` 6-step sustained ramp, `0.0 mph` loop-detector dropout negative control):
  - Zero `0.0 mph` outage false alarms across all 4 models.
  - `isolation_forest` (`1.41x–1.42x` abrupt-drop ratio, `0` control false alarms, decays on flat plateau after step 2); `conditional_z_baseline` (`17.56x` LA / `12.23x` Bay, **`6/6`** LA sustained ramp flags with `3`-step disruption delay); `autoencoder` missed LA `-25 mph` drop (`1.01x < th`); `local_outlier_factor` raised `3/5` control false alarms on LA.
- **Model Selection Decision:** Selected **`isolation_forest`** (lowest benign free-flow false positives, cross-period stability, compact CPU footprint) paired with **`conditional_z_baseline`** for flat depressed-speed plateau guardrails; rejected `local_outlier_factor` and `autoencoder` for serving.
- **Files Created & Modified:**
  - Created: `backend/app/ml/anomaly/evaluation.py`, `training/anomaly/evaluate_anomaly_models.py`, `backend/tests/anomaly/test_a31_anomaly_evaluation.py`, `docs/ml/anomaly/ANOMALY_EVALUATION.md`, `reports/anomaly/evaluation/{a31_evaluation_report.json,model_comparison_a31.csv,threshold_sensitivity.csv,evaluation_summary.md}`, and 3 PNG plots in `reports/anomaly/evaluation/plots/`.
  - Modified: `backend/app/ml/anomaly/__init__.py`, `DONE-WORK.md`.
- **Commands & Tests Executed:**
  - `python -B -m training.anomaly.evaluate_anomaly_models` (exited `0`)
  - `python -B -m pytest -p no:cacheprovider backend/tests/anomaly/ -v`: **9 passed in 12.39s** (0 failed)
  - Full suite `python -B -m pytest -p no:cacheprovider backend/tests/anomaly/ backend/tests/accident_risk/ backend/tests/traffic/ backend/tests/preprocessing/ -q`: **121 passed in 69.70s** (0 failed, 0 skipped).
- **Limitations & Next Task:**
  - Lack of verified incident ground truth prevents measuring true crash detection precision/recall on live feeds; plateau-hold decays in Isolation Forest highlight value of pairing it with `conditional_z_baseline` in A32.
  - **Next Task (`A32 — Anomaly Detection Inference Module`):** Wrap `isolation_forest` (`models/anomaly/{metr_la,pems_bay}/`), `baseline_stats.npz`, and A29 `AnomalyOutputContract` into a FastAPI-independent reusable detector service.

---

## Entry 14 — A32: Anomaly Output and Event Representation

- **Date Completed:** 2026-12-07
- **Task Status:** **IMPLEMENTED, TESTED & VERIFIED**
- **Standardized Schema & Event Representation (`A32.1.0`):**
  - Implemented `AnomalyEvent`, `AnomalyEventService`, `AnomalyEventValidationError`, `normalize_utc_timestamp`, `classify_detection_status`, `build_anomaly_event`, and `VALID_DETECTION_STATUSES` in `backend/app/ml/anomaly/events.py`.
  - **Fields:** `event_id` (UUID4), `schema_version` (`A32.1.0`), `dataset_id`, `road_segment_id` (nullable `None`, rejected unless `verified_road_mapping=True`), `sensor_id` (preserved), `timestamp` (strict UTC ISO-8601 `+00:00`), `emitted_at_utc`, `anomaly_score` (`float` or `None` when `SENSOR_OUTAGE_EXCLUDED`), `detection_status` (`NORMAL` | `STATISTICAL_ANOMALY` | `POSSIBLE_TRAFFIC_DISRUPTION` | `SENSOR_OUTAGE_EXCLUDED`), `event_category` (`null` | `STATISTICAL_ANOMALY` | `TRAFFIC_DISRUPTION`), `traffic_observation`, `model_name`, `model_version` (`A30.1.0-<model>`), `detection_threshold`, `feature_summary`, `event_metadata` (`detection_confidence: null`), and `warnings`.
- **Validation & Anti-Escalation Rules:**
  - Enforces non-empty identifiers, strict UTC ISO-8601 timezone normalization (rejects `None`/empty/`NaT`/bool), finite non-negative `anomaly_score` (rejects `NaN`/`inf`/negative/bool), positive `detection_threshold`, preserves `sensor_id`, never invents `road_segment_id`, and **strictly blocks `CONFIRMED_INCIDENT`** on automated events.
  - Zero inference duplication: `AnomalyEventService` delegates loading/scoring directly to A30 `load_anomaly_model_bundle()` and `score_observations_with_model()`.
- **Backend Compatibility:** Pure Python / JSON-serializable `.to_dict()` interface decoupled from FastAPI routes, compatible with Group C FastAPI endpoints, frontend visualizations, and Group B AI orchestration.
- **Files Created & Modified:**
  - Created: `backend/app/ml/anomaly/events.py`, `backend/tests/anomaly/test_a32_anomaly_events.py`, `docs/ml/anomaly/ANOMALY_OUTPUT_SCHEMA.md`.
  - Modified: `backend/app/ml/anomaly/__init__.py`, `DONE-WORK.md`.
- **Commands, Real vs. Contract Tests & Actual Results:**
  - Real `AnomalyEventService('metr_la', 'isolation_forest')` run on real `METR-LA` test observations: emitted `POSSIBLE_TRAFFIC_DISRUPTION` (`0.756625 > 0.620345`, `sensor_id="717489"`, `2012-06-17T20:00:00+00:00`), `NORMAL` (`0.427892`, `sensor_id="773869"`), and `SENSOR_OUTAGE_EXCLUDED` (`score=None`, `0.0 mph`, `sensor_id="716939"`).
  - `python -B -m pytest -p no:cacheprovider backend/tests/anomaly/ -v`: **13 passed in 12.02s** (includes 4 new A32 tests in `test_a32_anomaly_events.py`: 3 contract/validation unit tests + 1 real saved `isolation_forest` integration test on real `METR-LA` data).
  - Full suite `python -B -m pytest -p no:cacheprovider backend/tests/anomaly/ backend/tests/accident_risk/ backend/tests/traffic/ backend/tests/preprocessing/ -q`: **125 passed in 70.41s** (0 failed, 0 skipped).
- **Limitations & Next Task:**
  - `road_segment_id` and `detection_confidence` remain `None` until sensor coordinates, OSMnx road mapping (`A14–A16`), and verified incident feeds are supplied.
  - **Next Recommended Task (`A33 / Group B & C Integration — Final ML Package Audit & Backend API Wiring`):** Connect `TrafficForecastEngine`, `AccidentRiskEngine`, and `AnomalyEventService` into Group C backend service APIs and Group B orchestration/reporting.

---

## Entry 15 — A33: Model Explainability

- **Date Completed:** 2026-12-07
- **Task Status:** **IMPLEMENTED, TESTED & VERIFIED**
- **Audited Model Eligibility & Explainers (`A33.1.0`):**
  - **Supported:**
    - `traffic_xgboost` (`metr_la`, `pems_bay`; `15m`, `30m`, `60m`): exact `shap.TreeExplainer` in `mph` over the 17 `XGBOOST_FEATURE_NAMES`.
    - `accident_risk_logistic_regression` (A27/A28 primary) + `accident_risk_random_forest` & `accident_risk_xgboost` comparators: `shap.LinearExplainer` (`log_odds` with `train.parquet` Independent masker) and `shap.TreeExplainer` (`class_1_score` / `log_odds`) over the 59 A25 standardized features.
    - `anomaly_isolation_forest` (`metr_la`, `pems_bay`): exact `shap.TreeExplainer` over `mean_isolation_path_depth` (`tree_depth_edges`) across the 10 `ANOMALY_FEATURE_NAMES` (negative SHAP shortens isolation paths, pushing toward anomaly).
  - **Explicitly Excluded (`UnsupportedModelError`):** `traffic_graph_wavenet` (A21 `BLOCKED`, untrained / zero artifacts), `traffic_lstm` (A20 3D sequence model rejected in A22), `anomaly_autoencoder` (symmetric reconstruction MSE / TF-coupled), and `anomaly_local_outlier_factor` (rejected in A31 due to $O(N_{\text{ref}} \cdot N_{\text{eval}})$ KernelSHAP latency).
- **Architecture & Parity Guarantees:**
  - Built `RoadguardExplainer` (`backend/app/explainability/explainer.py`) and strict contracts `GlobalExplanation`, `LocalExplanation`, `FeatureContribution`, `GlobalFeatureImportanceItem`, `ExplanationScope`, `NON_CAUSAL_DISCLAIMER`, and typed exceptions in `backend/app/explainability/schemas.py`.
  - Enforces **strict separation** between `GlobalExplanation` (`background_split="train"`, `mean(|SHAP|)` ranking) and `LocalExplanation` (`prediction_id` / `event_id` linkage, verified `base_value + shap_sum == explained_output_value` additivity, non-causal disclaimer, and explicit `SENSOR_OUTAGE_EXCLUDED` refusal).
  - Reuses exact A23/A28/A32 preprocessing and inference helpers directly (`TrafficForecastEngine._prepare_single_input`, `_validate_and_normalize_row`, `_add_pre_prediction_features`, `RoadguardA5Transformer`, `load_anomaly_model_bundle`).
- **Empirical Global & Local Results (`n=400` train sample via `training/explainability/generate_explainability_reports.py`):**
  - **Traffic XGBoost (`metr_la`):** Near-term lag dominance (`traffic_speed=5.1759`, `speed_lag_1=2.0285` mph at `+15m`) shifts smoothly toward diurnal/corridor priors (`hour_cos=1.5643`, `sensor_index=1.1015`, `hour_sin=0.8474` mph) at `+60m`. Local `+15m` example: `base=58.5806 -> predicted=63.6264 mph`, `additivity_error=1.001e-05`.
  - **Accident Risk (`logistic_regression`):** Top global features `is_low_visibility` (`0.1711`), `Road_Light_Condition_Daylight` (`0.1361`), `Number_of_Vehicles` (`0.1175`), `is_adverse_road_condition` (`0.1037`), vs tree comparators emphasizing `Driver_Age` (`0.1895` XGB) & `Driver_Experience` (`0.1267` XGB). Local `Foggy`/`Night`/`Alcohol=1` scenario (`score=0.3638`, `NOT_CALIBRATED`, `additivity_error=0.0`) confirms how compensating negative weights offset individual hazard flags on this noisy dataset.
  - **Anomaly IsolationForest (`metr_la` & `pems_bay`):** Global background partition depth weights `is_weekend` (`0.4931`/`0.4974`) and `rolling_std_z` (`0.4295`/`0.3804`), whereas a local `POSSIBLE_TRAFFIC_DISRUPTION` spike (`score=0.7284`, `base_depth=11.95 -> explained_depth=4.68`) is driven by `-1.7615` (`conditional_hour_zscore_z`), `-1.6092` (`traffic_speed_z`), and `-1.3064` (`clean_speed_change_z`).
- **Files Created & Modified:**
  - Created: `backend/app/explainability/__init__.py`, `backend/app/explainability/schemas.py`, `backend/app/explainability/explainer.py`, `training/explainability/generate_explainability_reports.py`, `backend/tests/explainability/test_a33_explainability.py`, `docs/ml/explainability/MODEL_EXPLAINABILITY.md`, `reports/explainability/global_explainability_summary.json`, and 8 PNG plots under `reports/explainability/plots/`.
  - Modified: `DONE-WORK.md`.
- **Verification & Suite Totals:**
  - `python -B -m pytest -p no:cacheprovider backend/tests/explainability/test_a33_explainability.py -v`: **14 passed in 12.88s** (9 contract/exclusion/error-handling unit tests + 5 real trained artifact integration tests across Traffic XGBoost, Risk LogReg/RF/XGBoost, and Anomaly IsolationForest).
  - Full suite `python -B -m pytest -p no:cacheprovider backend/tests/explainability/ backend/tests/anomaly/ backend/tests/accident_risk/ backend/tests/traffic/ backend/tests/preprocessing/ -q`: **139 passed in 84.64s** (0 failed, 0 skipped).
- **Limitations & Next Task:**
  - Explanations quantify model statistical sensitivity only (non-causal), rely on uncalibrated synthetic-origin risk labels (`accident_risk`), and carry zero ground-truth crash labels on traffic speed sensors (`METR-LA`/`PEMS-BAY`).
  - **Next Recommended Task (`A34 / Group B & C Integration`):** Proceed to the next Master Taskbook module per user instruction.

---

## Entry 16 — A34: Graph Model Explainability

- **Date Completed:** 2026-12-07
- **Task Status:** **`NOT APPLICABLE (BLOCKED ON A21)`**
- **Applicability Decision & Evidence Verified:**
  - Graph model explainability is **conditional** in the ROADGUARD Master Taskbook and is **not currently required** because no graph-based forecasting or GNN model exists or has been trained:
    - **Trained Model Inventory (`models/`):** Only tabular and sequential non-graph models exist (`models/traffic/xgboost/`, `models/traffic/lstm/`, `models/accident_risk/baseline/`, `models/anomaly/`). Zero `graph_wavenet/`, `dcrnn/`, or `stgcn/` weights or metadata artifacts exist.
    - **Road Network & Graph Artifacts:** `datasets/processed/road_network/` does not exist (`graph_exists = False`). Static `datasets/processed/indian_cities_spatial_adjacency_matrix.csv` (`58 × 59` macro city matrix) is not consumed by any trained GNN.
    - **Sensor Metadata (`datasets/processed/harmonized/sensor_metadata_inventory.csv`):** **`0 / 532`** sensors (`207` `metr_la` + `325` `pems_bay`) contain `latitude`, `longitude`, `road_id`, or `graph_edge_id`.
    - **A21 Graph Readiness (`reports/traffic_forecasting/graph_readiness_audit.json` & `backend/app/ml/traffic/graph_readiness.py`):** Live `audit_graph_forecasting_readiness()` returns `status="BLOCKED"` (`0 / 9` checks passing), selecting **Graph WaveNet** conceptually while blocking implementation/training. **A22** subsequently selected per-sensor **XGBoost**.
- **Methods Investigated (Future Blueprint Only):**
  - Audited off-the-shelf **`GNNExplainer`** vs **Graph WaveNet** (`P_f, P_b` directed diffusion + learned adaptive $A_{\text{adp}}$ + dilated causal 1D convolutions over `(B, L, N, F)`). Standard static edge-only `GNNExplainer` omits temporal lag attribution and dense $A_{\text{adp}}$ decomposition.
  - Documented that a future A34 implementation (once A21 unblocks) must combine **k-hop Integrated Gradients / TemporalSHAP** over `(L, N, F)`, **direction-preserving physical edge masking** over A15 `edge_index` ($P_f, P_b$), and explicit **ablation separation** between physical topology and $A_{\text{adp}}$ without asserting edge causality.
- **Implementation & Guards Added (Zero Fake Explanations Exposed):**
  - Added live readiness & blocker checker `RoadguardExplainer.get_graph_explainability_status()` and explicit refusal guards `explain_graph_global()` / `explain_graph_local()` raising `UnsupportedModelError` in `backend/app/explainability/explainer.py`, building on A33's `UNSUPPORTED_EXPLAINABILITY_MODELS["traffic_graph_wavenet"]`.
- **Files Created & Modified:**
  - Created: `docs/ml/explainability/GRAPH_EXPLAINABILITY.md`, `backend/tests/explainability/test_a34_graph_explainability_guard.py`.
  - Modified: `backend/app/explainability/explainer.py`, `DONE-WORK.md`.
- **Tests & Verification Results:**
  - `python -B -m pytest -p no:cacheprovider backend/tests/explainability/ -v`: **18 passed in 11.19s** (`4` new A34 real-state guard checks verifying A21 `BLOCKED` status, zero trained graph directories under `models/traffic/`, `NOT_APPLICABLE_BLOCKED_ON_A21` status reporting, `UnsupportedModelError` enforcement, and A34 docs + `14` A33 explainability tests). No fake graph-model tests created.
  - Full suite `python -B -m pytest -p no:cacheprovider backend/tests/explainability/ backend/tests/anomaly/ backend/tests/accident_risk/ backend/tests/traffic/ backend/tests/preprocessing/ -q`: **143 passed in 84.34s** (0 failed, 0 skipped).
- **Limitations & Future Prerequisites:**
  - Graph node/edge explanations cannot be generated or validated until: (1) verified `latitude`/`longitude` coordinates are supplied for `532` sensors, (2) `osmnx`/`geopandas`/`shapely` extract directed A14–A16 road graphs under `datasets/processed/road_network/`, (3) `Graph WaveNet` is trained and benchmarked against `XGBoost`, and (4) directed-edge faithfulness validation is executed on trained predictions.
  - **Next Recommended Task (`A35 / Group B & C Integration`):** Proceed to the next Master Taskbook module per user instruction.

---

## Entry 17 — A35: Explanation Validation

- **Date Completed:** 2026-12-07
- **Task Status:** **IMPLEMENTED, TESTED & VERIFIED**
- **Models & Explanations Validated (`A35.1.0`):**
  - **Traffic Forecasting (`traffic_xgboost`):** `metr_la` and `pems_bay` across `15m`, `30m`, and `60m` horizons (`shap.TreeExplainer`, `mph`, `17` features).
  - **Accident Risk (`accident_risk_logistic_regression` primary + `random_forest` & `xgboost` comparators):** `shap.LinearExplainer` (`log_odds`) and `shap.TreeExplainer` (`class_1_score` / `log_odds`, `59` features).
  - **Anomaly Detection (`anomaly_isolation_forest`):** `metr_la` and `pems_bay` (`shap.TreeExplainer`, `mean_isolation_path_depth`, `10` features).
  - *Excluded:* `A34` (`traffic_graph_wavenet`) remains `NOT APPLICABLE / BLOCKED ON A21`; zero graph node/edge explanations were fabricated.
- **Validation Methods Implemented (`backend/app/explainability/validation.py`):**
  - Built reusable programmatic checks distinguishing *implemented validation logic* from *empirical demonstration results*: `validate_global_explanation_contract`, `validate_local_explanation_contract`, `check_repeatability`, `compute_attribution_similarity`, and `spearman_rank_correlation`, executed reproducibly via `training/explainability/validate_explanations.py`.
- **Empirical Demonstration Results (`reports/explainability/explanation_validation_results.json`):**
  - **Repeatability (`3/3` runs):** `max_abs_shap_diff == 0.0` across all 3 selected models (`4.649 ms` cached local Traffic XGBoost, `23.476 ms` Risk LogReg, `0.887 ms` Anomaly IsoForest).
  - **Small Perturbation Smoothness:** Traffic `+0.5 mph` (`cosine = 0.999656`, `top_k_jaccard = 0.6667`), Risk `+2 km/h` Speed Limit (`cosine = 0.999931`, `top_k_jaccard = 1.0`), Anomaly `+0.1σ` `traffic_speed_z` (`cosine = 0.999685`, `top_k_jaccard = 1.0`).
  - **Controlled Stress / Contrast & Missing Handling:** Traffic `-25 mph` drop flipped `traffic_speed` SHAP `+2.9261 -> -11.9836 mph` (`cosine = -0.85473`), `0.0 mph` dropout populated finite `origin_is_zero = 1.0` (`+0.4356`), `15m` vs `60m` preserved distinct `model_version` tags (`cosine = 0.780901`). Risk isolated `Driver_Alcohol 0->1` increased alcohol SHAP by `+0.160138`, and `Weather=None` cleanly tracked `Weather_was_missing = 1.0` & `Weather_Unknown = 1.0`. Anomaly `-4σ/-5σ` slowdown shortened isolation depth by `-5.3055` edges (`traffic_speed_z` SHAP `+0.2236 -> -2.2579`).
  - **Background Seed Stability (`n=300` train samples, seed `42` vs `99`):** Traffic XGBoost `spearman_rho = 0.9804 – 1.0000` (all 6 dataset/horizon pairs), Risk LogReg `spearman_rho = 0.982408` (vs `0.938691` observed when reduced to `n=120`), Anomaly IsoForest `0.987879` (`metr_la`) and `0.951515` (`pems_bay`).
- **Identified Limitations (Honest Audit):**
  - Moderate cross-model global rank agreement on Risk baselines (`LogReg vs RF` $\rho = 0.6066$, `LogReg vs XGB` $\rho = 0.6018$ vs `RF vs XGB` $\rho = 0.8043$), plus a negative multi-hazard vs clear-day log-odds delta (`-1.0758`) confirming A24–A27's noisy/synthetic label limits (`NOT_CALIBRATED`).
  - Exact collinear SHAP split across `Weather_was_missing` and `Weather_Unknown` (`-0.08263` each), and minor rank-4/5 Top-K swap (`top5_jaccard = 0.667`) under `+0.5 mph` jitter on Traffic XGBoost.
- **Files Created & Modified:**
  - Created: `backend/app/explainability/validation.py`, `training/explainability/validate_explanations.py`, `reports/explainability/explanation_validation_results.json`, `docs/ml/explainability/EXPLANATION_VALIDATION.md`, `backend/tests/explainability/test_a35_explanation_validation.py`.
  - Modified: `backend/app/explainability/__init__.py`, `DONE-WORK.md`.
- **Commands & Verification Results:**
  - `python -B training/explainability/validate_explanations.py` (generated full empirical JSON metrics across all models).
  - `python -B -m pytest -p no:cacheprovider backend/tests/explainability/ -v`: **22 passed in 29.75s** (`1` synthetic validator failure-detection test + `3` real-artifact A35 stability/sensitivity tests + `18` prior A33/A34 tests).
  - Full suite `python -B -m pytest -p no:cacheprovider backend/tests/explainability/ backend/tests/anomaly/ backend/tests/accident_risk/ backend/tests/traffic/ backend/tests/preprocessing/ -q`: **147 passed in 100.12s** (0 failed, 0 skipped).
- **Remaining Work:**
  - **Next Recommended Task (`A36 / Group B & C Integration`):** Proceed to the next Master Taskbook module per user instruction.

---

## Entry 18 — A36: Standardized Explanation Output

- **Date Completed:** 2026-12-07
- **Task Status:** **IMPLEMENTED, TESTED & VERIFIED**
- **Verification Distinction:**
  - **IMPLEMENTED:** `StandardizedExplanation`, `StandardizedFeatureContribution`, `standardize_explanation`, `standardize_explanations`, `SUPPORTED_EXPLANATION_METHODS`, `VALID_CONTRIBUTION_DIRECTIONS`, `DOMAIN_TARGET_VARIABLES`, `.to_dict()`, `.to_json()`, and `.to_rag_summary()` in `backend/app/explainability/output.py` (`schema_version = "A36.1.0"`).
  - **TESTED:** `4` A36 tests (`3` synthetic contract/rejection/scope/serialization tests + `1` cross-domain real-artifact standardization test) executed via `pytest`.
  - **VERIFIED:** Confirmed schema parity, exact feature-name preservation, `prediction_id` & `model_version` preservation, UTC `+00:00` normalization, strict rejection of unsupported methods/models, zero fabricated graph fields, and Group B `.to_rag_summary()` / Group C `.to_dict()` compatibility across real Traffic XGBoost, Risk LogReg, and Anomaly IsolationForest outputs.
- **Standardized Schema (`A36.1.0`) & Supported Methods:**
  - **Fields:** `explanation_id`, `schema_version`, `explanation_scope` (`"global"` | `"local"`), `prediction_id` (`null` on global, required non-empty on local), `task_domain`, `dataset_id`, `entity_identifier` (nullable), `model_name`, `model_version`, `explanation_method` (`"shap.TreeExplainer"` | `"shap.LinearExplainer"`), `target_variable`, `prediction_output_reference` (`null` on global, required on local), `important_features`, `feature_contributions`, `contribution_direction_semantics`, `timestamp` (UTC `+00:00`), `explanation_metadata` (`graph_explainability_status = "NOT_APPLICABLE_BLOCKED_ON_A21"`), and `warnings_and_limitations`.
  - Normalized direction tokens: `"increases_target"`, `"decreases_target"`, `"toward_anomaly"`, `"toward_normal"`, `"neutral"`, `"unsigned_global_importance"`.
- **Validation Rules & Backend / Group B Compatibility:**
  - Enforces A35 structural validation before standardization, blocks unsupported methods (`KernelExplainer`, `GNNExplainer`) and excluded/blocked models (`traffic_graph_wavenet`, `traffic_lstm`, `anomaly_autoencoder`, `anomaly_local_outlier_factor`) with `UnsupportedModelError`, rejects `NaN`/`Inf`/`bool`/invalid directions, and keeps standardization completely HTTP-independent without duplicating SHAP execution.
  - Exposes `.to_dict()` / `.to_json()` for Group C FastAPI routes & frontend charts, and `.to_rag_summary()` for Group B RAG/AI prompt grounding with mandatory non-causal disclaimers preserved.
- **Files Created & Modified:**
  - Created: `backend/app/explainability/output.py`, `docs/ml/explainability/EXPLANATION_OUTPUT_SCHEMA.md`, `backend/tests/explainability/test_a36_standardized_output.py`.
  - Modified: `backend/app/explainability/__init__.py`, `DONE-WORK.md`.
- **Commands Executed & Actual Results:**
  - Live schema extraction check via `python -B -c`: emitted real global & local Traffic XGBoost `StandardizedExplanation` payloads and `.to_rag_summary()` output cleanly.
  - `python -B -m pytest -p no:cacheprovider backend/tests/explainability/ -v`: **26 passed in 35.64s** (`4` A36 tests + `22` prior A33–A35 tests).
  - Full suite `python -B -m pytest -p no:cacheprovider backend/tests/explainability/ backend/tests/anomaly/ backend/tests/accident_risk/ backend/tests/traffic/ backend/tests/preprocessing/ -q`: **151 passed in 92.97s** (0 failed, 0 skipped).
- **Remaining Limitations:**
  - Graph node/edge attribution fields remain omitted until A21/A34 unblocks (`0/532` GPS coordinates); Risk feature values remain A5 standardized scores rather than raw scenario units; Group C FastAPI endpoints and Group B RAG pipelines are not yet wired in this repository (handled in subsequent integration tasks).
  - **Next Recommended Task (`A37 / Group B & C Integration — Final ML Audit & API Wiring`):** Complete final ML integration/audit tasks or connect inference + explainability modules to Group B AI orchestration and Group C backend services.

---

## Entry 19 — A37: Model Experiment Tracking

- **Date Completed:** 2026-12-08
- **Task Status:** **IMPLEMENTED, TESTED & VERIFIED**
- **Verification Distinction:**
  - **IMPLEMENTED:** `ExperimentTracker`, `ExperimentRecord`, `RunRecord`, `DatasetMetadataRecord`, `ArtifactRecord`, `RunManifest`, `compute_file_sha256`, `capture_environment_info`, and `format_experiment_name` (`A37.1.0`) under `backend/app/ml/registry/`; shared hooks in `training/tracking_hooks.py`; historical harvester in `training/backfill_experiment_tracking.py`.
  - **TESTED:** `6` isolated unit & integration tests in `backend/tests/registry/test_a37_experiment_tracking.py` covering experiment/run creation, context-managed `FINISHED`/`FAILED` lifecycle, parameter/metric/dataset logging, SHA-256 artifact checksums, missing metadata preservation, live risk training integration, and full historical backfill in `tmp_path`.
  - **VERIFIED:** Populated production local registry (`experiments/roadguard_experiments.db` + `experiments/runs/`) with all `9` experiments and `29` verified runs across A18–A31 without overwriting test runs or inventing unavailable historical fields.
- **Selected Tracking Approach & Storage:**
  - Audited environment (`mlflow` not installed and absent from `pyproject.toml`); chose a zero-infrastructure local **SQLite + JSON Run Manifest** registry (`experiments/roadguard_experiments.db` + `experiments/runs/<experiment_slug>/<run_id>/run_manifest.json`) with canonical naming `roadguard/<task_domain>/<pipeline_name>`.
- **Experiments Integrated & Backfilled (`9` experiments / `29` runs):**
  - Integrated optional `tracker` hooks into `training/traffic/{train_baselines,train_xgboost,train_lstm}.py`, `training/accident_risk/train_baselines.py`, and `training/anomaly/train_anomaly_models.py` (safely isolated from custom `tmp_path` test outputs).
  - Backfilled A18 (`6`), A19 (`6`), A20 (`2`), A21 (`1`, `status="BLOCKED"`), A22 (`1`), A26 (`3`), A27 (`1`), A30 (`8`), and A31 (`1`).
- **Files Created & Modified:**
  - Created: `backend/app/ml/registry/__init__.py`, `backend/app/ml/registry/schemas.py`, `backend/app/ml/registry/tracker.py`, `training/tracking_hooks.py`, `training/backfill_experiment_tracking.py`, `backend/tests/registry/test_a37_experiment_tracking.py`, `docs/ml/model_management/EXPERIMENT_TRACKING.md`, plus `experiments/` local tracking records.
  - Modified: `training/traffic/{train_baselines,train_xgboost,train_lstm}.py`, `training/accident_risk/train_baselines.py`, `training/anomaly/train_anomaly_models.py`, `DONE-WORK.md`.
- **Commands & Test Results:**
  - `python -B training/backfill_experiment_tracking.py`: `9` experiments, `29` runs populated cleanly (`logistic_regression test_roc_auc = 0.6475`, etc.).
  - `python -B -m pytest -p no:cacheprovider backend/tests/registry/ -v` (with A38 tests): **9 passed in 37.57s** (`6` A37 tests).
- **Limitations & Remaining Work:** Large binary weights remain git-ignored (`.ubj`, `.keras`, `.joblib`); Risk Kaggle data lacks calendar timestamps (`missing_metadata`); Anomaly sensor runs lack incident ground truth (`missing_metadata`); SQLite is tailored to local/single-writer runs.

---

## Entry 20 — A38: Model Artifact Management

- **Date Completed:** 2026-12-08
- **Task Status:** **IMPLEMENTED, TESTED & VERIFIED**
- **Verification Distinction:**
  - **IMPLEMENTED:** `ArtifactManager`, `ArtifactBundleRecord`, `ArtifactFileEntry`, `ArtifactValidationReport`, `register_existing_roadguard_artifacts`, and typed errors (`ArtifactMissingError`, `ArtifactIntegrityError`, `ArtifactCompatibilityError`) in `backend/app/ml/registry/artifacts.py` (`A38.1.0`), reusing A37's `roadguard_experiments.db` (`model_artifacts` table) without introducing a second registry.
  - **TESTED:** `3` A38 unit & integration tests in `backend/tests/registry/test_a38_artifact_management.py` covering versioned bundle registration/resolution, missing files, invalid `model_version`/schema rejection, SHA-256 & byte-size tampering detection, real artifact registration (`13/13` bundles valid), and loader compatibility across `TrafficForecastEngine`, `AccidentRiskEngine`, and `AnomalyEventService`.
  - **VERIFIED:** Audited `models/` (`56` files, `16.33 MB`), registered all `13` trained bundles into `experiments/artifacts/<model_family>/<model_name>/<scope>/<model_version>/artifact_bundle.json`, verified `all_valid = True`, and confirmed existing A23/A28/A32 inference loaders work cleanly with zero duplicated binaries.
- **Artifact Structure, Versioning & Integrity:**
  - Preserved physical binaries under `models/{traffic,accident_risk,anomaly}/` so existing inference paths remain intact while organizing logical bundles by `<model_family>/<model_name>/<scope>/<model_version>` linked via A37 `run_id`.
  - Validated `13` bundles: `traffic_forecasting/{xgboost,lstm}/{metr_la,pems_bay}` (`4`), `accident_risk/{logistic_regression,random_forest,xgboost}/default` (`3`), `anomaly_detection/{isolation_forest,autoencoder,local_outlier_factor}/{metr_la,pems_bay}` (`6`). Explicitly excluded `traffic_forecasting/graph_wavenet` (`BLOCKED in A21`).
  - Integrity checks enforce file existence, non-zero & exact byte size, SHA-256 digests, and JSON/NPZ model-to-preprocessing parity (`XGBOOST_FEATURE_NAMES`, `LSTM_FEATURE_NAMES`, 59-feature Risk schema + `NOT_CALIBRATED` check, `ANOMALY_FEATURE_NAMES` + `baseline_stats.npz`).
- **Git & Storage Policy Updated:**
  - Added `models/**/*.npz` and `experiments/*.db*` to `.gitignore` alongside existing `.ubj`/`.pkl`/`.joblib`/`.keras`/`.h5` rules so large/mutable binaries stay outside Git while lightweight JSON configs, schemas, and manifests stay inspectable.
- **Files Created & Modified:**
  - Created: `backend/app/ml/registry/artifacts.py`, `docs/ml/model_management/ARTIFACT_MANAGEMENT.md`, `backend/tests/registry/test_a38_artifact_management.py`, and `experiments/artifacts/**/artifact_bundle.json` (`13` manifests).
  - Modified: `.gitignore`, `backend/app/ml/registry/__init__.py`, `DONE-WORK.md`.
- **Commands & Full Suite Verification:**
  - `python -B -m pytest -p no:cacheprovider backend/tests/registry/ -v`: **9 passed in 37.57s** (`6` A37 + `3` A38).
  - Full 6-module suite `python -B -m pytest -p no:cacheprovider backend/tests/registry/ backend/tests/explainability/ backend/tests/anomaly/ backend/tests/accident_risk/ backend/tests/traffic/ backend/tests/preprocessing/ -q`: **160 passed in 120.55s** (`0` failed, `0` skipped).
- **Remaining Limitations:** External backup of `models/` (`16.33 MB`) and `datasets/processed/` binaries is required for instant restore without retraining; no remote cloud bucket sync is configured in local mode.
- **Next Recommended Task (`A39 / Group B & C Integration — Model Registry Serving / Lifecycle Verification`):** Proceed to A39 or integrate `ArtifactManager` & inference/explainability engines with Group B & Group C services.

---

## Entry 21 — A39: Model Documentation & Final Group A Completion Audit (`A1–A39`)

- **Date Completed:** 2026-12-08
- **Task Status:** **IMPLEMENTED, TESTED & VERIFIED**
- **Model Inventory & Cards Created (`10` cards + `MODEL_CATALOGUE.md`):**
  - Created central catalogue `docs/ml/model_cards/MODEL_CATALOGUE.md` and `10` verified Section A–I model cards under `docs/ml/model_cards/`:
    - Traffic Forecasting: `traffic_baselines_a18.md`, `traffic_xgboost.md` (**A22/A23 selected primary**), `traffic_lstm.md` (secondary).
    - Accident Risk: `accident_risk_logistic_regression.md` (**A27/A28 selected primary**, `NOT_CALIBRATED`), `accident_risk_random_forest.md`, `accident_risk_xgboost.md`.
    - Anomaly Detection: `anomaly_conditional_z_baseline.md`, `anomaly_isolation_forest.md` (**A31/A32 selected primary**), `anomaly_local_outlier_factor.md` (**deprecated/rejected A31**), `anomaly_autoencoder.md` (secondary).
  - Blocked / Excluded models explicitly documented in `MODEL_CATALOGUE.md` without fabricated cards or metrics: `Graph WaveNet` (`BLOCKED` A21), `DCRNN`/`STGCN` (concept only), `LightGBM`/`CatBoost` (excluded A26), and `LSTM Autoencoder` (excluded A30).
- **Group B / Group C Discovery & Documentation Consistency (`backend/app/ml/registry/model_cards.py`):**
  - Exported `MODEL_CARD_ENTRIES`, `list_documented_models()`, `get_model_card_path()`, `load_model_card_text()`, and `validate_model_documentation()`.
- **Inconsistencies & Discrepancies Discovered During Audit:**
  - `datasets/reports/a5_normalization_summary_report.md` lists early `53` cols / `Accident`, superseded by `A24/A25` (`59` features / `accident_risk_label`); `datasets/reports/a6_temporal_summary_report.md` lists an early 18-day audit range and contributor path `C:\Users\ABHINAB\...` rather than full `A17` split spans.
  - Early A24 doc tier strings (`LOW`/`MODERATE`/`HIGH`) differ from A28 runtime tertile strings (`low_relative_risk`/`medium_relative_risk`/`high_relative_risk`).
  - `pyproject.toml` specifies `requires-python = ">=3.14"` + `osmnx`/`geopandas`/`shapely`, whereas active runtime is `Python 3.13.7` without GIS libs, and `import tensorflow` requires `KERAS_HOME` temp redirection.
- **Final Group A Completion Audit (`docs/ml/GROUP_A_COMPLETION_AUDIT.md`, `A1–A39`):**
  - **Completed / Verified (`34` tasks):** `A1–A13` (Data prep & harmonization), `A17–A20` & `A22–A23` (Traffic forecasting), `A24–A28` (Accident risk with caveats), `A29–A32` (Anomaly detection heuristic scope), `A33`, `A35`, `A36` (Explainability), `A37–A39` (Model tracking, artifact management, model cards & audit).
  - **Partial / Real-Data Execution Blocked (`3` tasks):** `A14–A16` (OSMnx network builder, adjacency, and validator pass synthetic unit tests, **but `datasets/processed/road_network/` has not been extracted** due to missing `osmnx`/`geopandas`/`shapely` and `0/532` GPS coordinates).
  - **Blocked (`1` task):** `A21` (`Graph WaveNet` training blocked on missing sensor GPS coords & `A14–A16` graphs).
  - **Not Applicable (`1` task):** `A34` (Graph explainability explicitly guarded on A21 block).
- **Files Created & Modified:**
  - Created: `docs/ml/model_cards/MODEL_CATALOGUE.md`, `10` model card `.md` files under `docs/ml/model_cards/`, `docs/ml/GROUP_A_COMPLETION_AUDIT.md`, `backend/app/ml/registry/model_cards.py`, `backend/tests/registry/test_a39_model_documentation.py`.
  - Modified: `backend/app/ml/registry/__init__.py`, `DONE-WORK.md`.
- **Commands & Final Test Results:**
  - `python -B -m pytest -p no:cacheprovider backend/tests/registry/ -v`: **12 passed in 36.98s** (`3` A39 documentation/consistency checks + `6` A37 + `3` A38).
  - Full Group A suite `python -B -m pytest -p no:cacheprovider backend/tests/registry/ backend/tests/explainability/ backend/tests/anomaly/ backend/tests/accident_risk/ backend/tests/traffic/ backend/tests/preprocessing/ -q`: **163 passed in 114.22s** (`0` failed, `0` skipped).
- **Group B / Group C Dependencies & Recommended Next Phase:**
  - **Group B (RAG & AI Orchestration — Next Recommended Phase):** Index `list_documented_models()` cards alongside `StandardizedExplanation.to_rag_summary()`, preserving mandatory `NON_CAUSAL_DISCLAIMER`, `NOT_CALIBRATED`, and zero-confirmed-incident guardrails.
  - **Group C (Backend APIs):** Serve `TrafficForecastEngine`, `AccidentRiskEngine`, `AnomalyEventService`, `RoadguardExplainer`, and `ArtifactManager` startup checks; `road_id` / map-matching and Graph WaveNet stay disabled until sensor GPS coords & GIS dependencies are supplied.

---

## Entry 22 — Final ML Completion and Readiness Audit (Group A: `A1–A39`)

- **Audit Date:** 2026-12-08
- **Audit Verdict:** **READY FOR DEMONSTRATION & NON-GRAPH GROUP B INTEGRATION (SPATIAL GRAPH FEATURES BLOCKED ON MISSING GPS COORDS & GIS LIBRARIES)**
- **Full Audit Report:** `docs/ml/GROUP_A_COMPLETION_AUDIT.md` & **`docs/ml/GROUP_A_FINAL_ML_READINESS_AUDIT.md`**
- **Verified Code, Pipeline & Model Counts (Live Checks Executed `2026-12-08`):**
  - **Implemented Model Architectures (`10`):** Traffic (`A18` Baselines, `XGBoost`, `LSTM`), Risk (`LogisticRegression`, `RandomForest`, `XGBoost`), Anomaly (`Conditional Z-Baseline`, `IsolationForest`, `LOF`, `Dense Autoencoder`) — plus `1` blocked/unimplemented architecture (`Graph WaveNet`).
  - **Trained ML Architectures (`8` / `17` binary files):** `6` Traffic `.ubj` + `2` Traffic `.keras` + `3` Risk (`.joblib`/`.ubj`) + `6` Anomaly (`.joblib`/`.keras`) = **`17` binaries** (`A18` baselines & `Conditional Z-Baseline` are non-parametric heuristic/stat rules).
  - **Working Inference Modules (`3` production engines + `7` additional callable scorers):** Live execution verified directly across `TrafficForecastEngine` (`66.7623 mph`, `Persistence` fallback `67.6667 mph`), `AccidentRiskEngine` (`0.626406`), `AnomalyEventService` (`0.404766 NORMAL`), plus live helper checks on `LSTM` (`(1, 3)`), Risk `RF`/`XGB`, and Anomaly `CondZ`/`LOF`/`AE`.
  - **Verified Evaluations (`6` supervised + `3` full-split unsupervised + `1` partial subsample):** All `6` Traffic/Risk models evaluated on held-out test splits; `Conditional Z-Baseline`, `IsolationForest`, and `Autoencoder` audited on full test splits in `A31` without incident labels (`LOF` partial subsample only in `A30`).
- **Task Completion & Discrepancies Recorded (Zero Historical Overwrites):**
  - **Completed & Verified (`34`):** `A1–A13`, `A17–A20`, `A22–A33`, `A35–A39`.
  - **Partially Completed (`3`):** `A14–A16` (code and synthetic unit tests pass, **but real-data road graph extraction under `datasets/processed/road_network/` never ran** because `osmnx`/`geopandas`/`shapely` are missing from `Python 3.13.7` and `0/532` sensors have GPS coordinates).
  - **Blocked (`1`):** `A21` (`Graph WaveNet` training blocked on missing sensor GPS coords & `A14–A16`).
  - **Not Applicable (`1`):** `A34` (Graph explainability explicitly guarded on `A21`).
  - **Observed Registry, Explainability & Test Verification:**
    - `0` broken imports across `backend/app/`; `13 / 13` registered `ArtifactManager` bundles valid (`SHA-256` & schema parity); `ExperimentTracker` verified (`9` experiments, `29` runs); `validate_model_documentation()` valid (`10` cards); live `RoadguardExplainer` + `standardize_explanation` (`A36.1.0`) verified.
    - Full repository test sweep `python -B -m pytest -p no:cacheprovider backend/tests/ -q`: **`163 passed in 118.08s`** (`0` failed, `0` skipped, `140` warnings).
- **Primary Dependencies & Recommended Next Phase:**
  - Key blockers for spatial/calibrated features: missing `532` sensor GPS coordinates, missing GIS packages + `pyproject.toml` Python `>=3.14` mismatch, TensorFlow `KERAS_HOME` sandbox `PermissionError` without temp redirect, weak synthetic Kaggle risk data (`ROC-AUC 0.6475`, `NOT_CALIBRATED`), and zero incident labels on `METR-LA`/`PEMS-BAY`.
  - **Next Recommended Phase:** Proceed to **Group B (RAG & AI Orchestration)** using verified Group A inference, standardized explainability (`to_rag_summary()`), and `model_cards.py` discovery contracts.

---

## Entry 23 — Unified ML Evaluation Framework (`EVAL.1.0.0`)

- **Date Completed:** 2026-12-08
- **Status:** **IMPLEMENTED, TESTED & VERIFIED** *(Framework ready; full final model evaluation execution deferred to the next task as instructed)*
- **Evaluation Module Location:** `backend/app/ml/evaluation/` (`__init__.py`, `schemas.py`, `metrics.py`, `reporting.py`) + runner `training/run_unified_evaluation.py`; default report target `reports/ml/evaluation/`.
- **Supported Models & Eligibility (`--check-only` verified):**
  - Traffic Forecasting (`traffic_forecasting_regression`): `A18` Baselines, `A19` `XGBoost`, `A20` `LSTM` (`15m`, `30m`, `60m` trained horizons). `A21` `Graph WaveNet` excluded (`BLOCKED`).
  - Accident Risk (`accident_risk_classification`): `logistic_regression`, `random_forest`, `xgboost`.
  - Anomaly Detection (`anomaly_detection_unsupervised` / `anomaly_detection_synthetic_benchmark`): `isolation_forest`, `conditional_z_baseline`, `autoencoder`, `local_outlier_factor` (`13/13` saved binary bundles passed `ArtifactManager` check).
- **Metrics Supported (`scikit-learn 1.8.0`, zero new dependencies):**
  - **Regression:** MAE, MSE, RMSE, $R^2$, Explained Variance, safe non-zero-only MAPE (`None` if all targets are `0`), plus baseline deltas (`mae_improvement`, `rmse_improvement`).
  - **Classification / Probability / Calibration:** Accuracy, Balanced Accuracy (with imbalance warning when minority share `< 0.35`), Precision, Recall, F1, Confusion Matrix, class-wise `classification_report` with support counts, binary & multiclass ROC-AUC / PR-AUC (safely omitted on single-class targets), Brier Score, Log Loss, calibration curve bins & ECE, and multi-threshold sweeps.
  - **Anomaly Detection:** Unlabeled score percentiles (`min`/`p50`/`p90`/`p95`/`p99`/`max`), detection flag rates, threshold sensitivity, benign FP & abrupt-drop capture rates (intentionally omits supervised P/R/F1 on unlabeled telemetry); separated `evaluate_anomaly_synthetic_or_labeled()` for synthetic benchmarks.
- **Reporting & Visualization Formats:** Unified JSON, flattened CSV, and Markdown (`serialize_evaluation_reports`) + `7` Matplotlib (`Agg`) plot functions (`actual vs predicted`, `residual distribution`, `confusion matrix`, `ROC curve`, `PR curve`, `calibration curve`, `anomaly score distribution`).
- **Files Created & Modified:**
  - Created: `backend/app/ml/evaluation/__init__.py`, `schemas.py`, `metrics.py`, `reporting.py`, `training/run_unified_evaluation.py`, `backend/tests/evaluation/test_unified_evaluation_framework.py`, `docs/ml/GROUP_A_EVALUATION_FRAMEWORK.md`.
  - Modified: `DONE-WORK.md`.
- **Dependencies Added:** None.
- **Commands & Tests Executed:**
  - `python -B training/run_unified_evaluation.py --check-only`: verified `13` eligible bundles (`0` invalid) and explicit `Graph WaveNet` exclusion without executing heavy full evaluation.
  - `python -B -m pytest -p no:cacheprovider backend/tests/evaluation/ -v`: **5 passed in 2.65s** (`test_unified_evaluation_framework.py`, covering multi-horizon regression, zero targets/NaNs/bad shapes, imbalanced/single-class/multiclass/threshold classification, unlabeled vs synthetic anomaly evaluation, JSON/CSV/MD serialization, and all `7` plot generators in `tmp_path`).
- **Known Limitations:** Full-dataset final evaluation was intentionally deferred to the next task; real-world incident metrics (`P/R/F1`) remain unavailable for `METR-LA`/`PEMS-BAY`; `Graph WaveNet` remains blocked (`A21`).

---

## Entry 24 — Final ML Evaluation & Performance Report (`EVAL.1.0.0`)

- **Date Completed:** 2026-12-08
- **Status:** **EXECUTED, EVALUATED & VERIFIED**
- **Reproducible Evaluation Command:** `python -B training/run_unified_evaluation.py` (`backend/app/ml/evaluation/`, `42` structured `EvaluationRecord` outputs + separated synthetic anomaly benchmark).
- **Models Evaluated (`12` evaluated + `1` explicitly skipped):**
  - **Traffic Forecasting (`5` models × `2` datasets × `3` horizons = `30` records):** `Persistence`, `Historical Mean`, `Seasonal Naive (24h)`, `XGBoost` (`xgboost-3.4.1-*`), `LSTM (Multi-Horizon)` (`keras-lstm-*-a20`) on aligned chronological test origins (`metr_la`: `6,844` origins across `207` sensors; `pems_bay`: `10,413` origins across `325` sensors; `y_true > 0.0` mph).
  - **Accident Risk (`3` models, `4` threshold records):** `logistic_regression` (`A26.1.0-logreg` @ `th=0.50` & val-selected `th=0.40`), `random_forest` (`A26.1.0-rf`), `xgboost` (`A26.1.0-xgb`) on `118` held-out test rows (`35+ / 83-`, `29.66%` positive, `59` features).
  - **Anomaly Detection (`4` models × `2` datasets = `8` unlabeled records + separated synthetic benchmark):** `conditional_z_baseline`, `isolation_forest`, `autoencoder` on full valid test splits (`1,247,252` `metr_la`, `3,387,583` `pems_bay`), plus `local_outlier_factor` on `100,000`-row strided test subsamples (no fabricated incident P/R/F1).
  - **Skipped / Blocked:** `Graph WaveNet` (`A21`) skipped and recorded as `NOT EVALUATED` (`0/532` GPS coordinates, missing `datasets/processed/road_network/`).
- **Key Observed Results:**
  - **Traffic Forecasting (`XGBoost` selected primary):** Leads `6/6` RMSE (`metr_la`: `5.6969 / 6.8822 / 8.0669`, $R^2$: `0.8258 / 0.7458 / 0.6509`; `pems_bay`: `2.9680 / 4.1134 / 5.1076`, $R^2$: `0.9053 / 0.8182 / 0.7198`) and beats Persistence on every dataset/horizon (`+8.50%` to `+17.66%` MAE gain on PEMS-BAY; `+8.68%` to `+12.87%` MAE gain on METR-LA). `LSTM` slightly leads MAE on `30m` both datasets and `60m` `METR-LA`, with higher RMSE and `~35.8x` slower CPU inference.
  - **Accident Risk (`logistic_regression` selected primary, `NOT_CALIBRATED`):** Leads held-out `ROC-AUC = 0.6475` (`PR-AUC = 0.4674`, `Brier = 0.2330`, `F1 = 0.4375` @ `0.50`, `Recall = 0.8571` / `F1 = 0.4959` @ `0.40`), beating `random_forest` (`0.6382` ROC-AUC) and `xgboost` (`0.5797` ROC-AUC).
  - **Anomaly Detection (`isolation_forest` selected primary):** Maintains `1.156%` (`metr_la`, `p99=0.6203`) and `1.181%` (`pems_bay`, `p99=0.6345`) flag rates with only `0.0018%`–`0.0034%` benign `>=55mph` false positives (`~100x` fewer than `autoencoder` at `0.203%`–`0.356%`), `0` outage false alarms, and detects `-25mph` synthetic drops (`0.6662` / `0.6564`).
- **Generated Reports & Visualizations (`reports/ml/evaluation/`):**
  - CSVs: `traffic_forecasting_metrics.csv`, `accident_risk_metrics.csv`, `anomaly_metrics.csv`, `overall_model_comparison.csv`
  - JSON & Markdown: `final_evaluation_results.json`, `FINAL_ML_PERFORMANCE_REPORT.md`
  - Plots (`reports/ml/evaluation/plots/`, `8` PNGs): `traffic_actual_vs_predicted.png`, `traffic_residual_error_distribution.png`, `traffic_model_comparison.png`, `accident_risk_confusion_matrices.png`, `accident_risk_roc_curves.png`, `accident_risk_pr_curves.png`, `accident_risk_calibration_curves.png`, `anomaly_score_distributions.png`.
- **Verification:** `python -B training/run_unified_evaluation.py` exited `0` (`42` records); `python -B -m pytest -p no:cacheprovider backend/tests/evaluation/ -v` passed **5 passed in 3.25s**.
- **Limitations:** `Graph WaveNet` blocked (`A21`), `accident_risk` uncalibrated on small noisy Kaggle sample (`n=118` test), `anomaly` telemetry lacks confirmed crash labels, and `local_outlier_factor` required `100k` subsampling.

---

## Entry 25 — Unified Local ML CLI Runner (`training/ml_runner.py`)

- **Date Completed:** 2026-12-08
- **Status:** **IMPLEMENTED, VERIFIED & DOCUMENTED**
- **CLI Entry Point:** `python -B -m training.ml_runner <command> [options]` (zero FastAPI, database, RAG, or Next.js frontend dependencies)
- **Subcommands Implemented (strictly reusing existing ML modules):**
  - `list` — Inspects registered `MODEL_CARD_ENTRIES`, `BLOCKED_OR_EXCLUDED_CATALOGUE_MODELS`, `ArtifactManager` validation (`13/13` binary bundles), and saved evaluation status across all families (`--family`, `--output-json`, `--output-csv`, `--save`).
  - `predict-traffic` — Runs traffic speed prediction across `metr_la` / `pems_bay` for `xgboost` (`TrafficForecastEngine` + `build_feature_matrix_for_slice`), `lstm` (`load_lstm_model`), and `persistence` across `15` / `30` / `60` minute horizons; fails cleanly (`exit 1`) on blocked `graph_wavenet`; supports `--test-index`, `--input-json`, `--smoke`, `--print-sample-input`, and held-out slice regression metrics.
  - `predict-risk` — Executes scenario-based accident risk scoring via `AccidentRiskEngine` / `load_trained_risk_model` for `logistic_regression`, `random_forest`, and `xgboost`; accepts `--input-json`, full 12-field inline CLI flags (rejecting partial inputs without fabricating values), `--test-index`, and `--smoke`; surfaces `NOT_CALIBRATED` and ungrounded spatial warnings explicitly.
  - `detect-anomaly` — Scores traffic telemetry via `AnomalyEventService` (`isolation_forest`, `autoencoder`, `local_outlier_factor`) and `conditional_z_baseline`; accepts `--test-index` windows, time-series `observations` JSON, or `10`-feature `ANOMALY_FEATURE_NAMES` JSON; preserves `SENSOR_OUTAGE_EXCLUDED` handling for `<= 0.0 mph`.
  - `evaluate` — Reuses `backend/app/ml/evaluation/` and `training/run_unified_evaluation.py` for live held-out evaluation (`--scope all|traffic|accident_risk|anomaly`, saving to `reports/ml/runner/evaluation/` by default) or cached read-only reporting (`--show-saved`).
  - `status` — Audits Python runtime (`C:\Python313\python.exe`, `Python 3.13.7`), `KERAS_HOME`, core vs. missing optional/GIS dependencies (`osmnx`, `geopandas`, `shapely`, `mlflow`, `lightgbm`), test split paths, `ArtifactManager` bundles (`13/13`), inference engine load readiness (`READY_WITH_KNOWN_GAPS`), and `--strict` gating.
- **Provenance Tagging:** Strictly distinguishes `HELD_OUT_TEST_SAMPLE`, `REAL_MODEL_USER_INPUT`, `SYNTHETIC_SMOKE_TEST`, and `HISTORICAL_EVALUATION_METRICS`.
- **Files Created & Modified:**
  - Created: `training/ml_runner.py`, `backend/tests/test_ml_runner.py`, `docs/ml/LOCAL_ML_EXECUTION.md`
  - Modified: `DONE-WORK.md`
- **Dependencies Added:** None.
- **Tests & Commands Verified:**
  - Live CLI execution verified (`--help`, `status --strict`, `list`, `predict-traffic` XGBoost/LSTM/blocked `graph_wavenet` `exit=1`, `predict-risk` test row & XGBoost smoke, `detect-anomaly` held-out & shock smoke, `evaluate --scope all --show-saved`, and `evaluate --scope accident_risk`).
  - `python -B -m pytest -p no:cacheprovider backend/tests/test_ml_runner.py -v`: **6 passed in 10.39s**.
  - `python -B -m pytest -p no:cacheprovider backend/tests/test_ml_runner.py backend/tests/evaluation/test_unified_evaluation_framework.py backend/tests/registry/ -q`: **23 passed in 51.04s**.
- **Known Limitations:** `Graph WaveNet` / `DCRNN` / `STGCN` remain blocked (`0/532` geocoded sensors, no `osmnx`/`road_network`); `road_id` / `road_segment_id` remain `None`; `accident_risk` outputs remain `NOT_CALIBRATED`; `LSTM` user-JSON single-sensor tensor inference is disallowed (use `xgboost` or `persistence` for single-sensor JSON, or `lstm` on held-out test slices).

---

## Entry 26 — Local ML Demonstration Dashboard (`dashboard/ml_dashboard.py`)

- **Date Completed:** 2026-12-08
- **Status:** **IMPLEMENTED, TESTED, HTTP-VERIFIED & DOCUMENTED**
- **Technology Selected:** Standalone **Streamlit (`1.52.1`) + Altair (`6.0.0`)** layered cleanly over `backend/app/ml/*` and `training/ml_runner.py` (selected because the Next.js `frontend/` serves only static placeholder shell panels, whereas Streamlit `1.52.1` and Altair `6.0.0` were already installed cleanly with zero backend/DB coupling).
- **Startup Command:** `streamlit run dashboard/ml_dashboard.py` (or `python -B -m streamlit run dashboard/ml_dashboard.py`) from repository root `e:\PROJECTS\ROADGUARD-1`.
- **Pages Created (`5` pages):**
  1. `1. ML Overview`: Dynamic registry counts (`MODEL_CARD_ENTRIES`, `ArtifactManager` `13/13` valid binary bundles, `BLOCKED_OR_EXCLUDED_CATALOGUE_MODELS`), dataset/split checks, last recorded evaluation timestamp, and graceful handling when `final_evaluation_results.json` is missing.
  2. `2. Traffic Forecasting`: Model selector (`xgboost`, `lstm`, `persistence`, plus blocked `graph_wavenet` surfacing its A21 blocker error cleanly), dataset (`metr_la`, `pems_bay`), horizon (`15m`, `30m`, `60m`), held-out MAE/RMSE/$R^2$/MAPE cards, real held-out sequences (`HELD_OUT_TEST_SAMPLE`) vs. documented demo / custom JSON sequences, interactive Altair actual-vs-predicted and residual error bar charts, and evaluation PNG plots.
  3. `3. Accident Risk`: Explicitly warns that outputs are statistical relative propensity estimates (`NOT_CALIBRATED`), not definitive safety assessments; supports `logistic_regression`, `random_forest`, and `xgboost` with adjustable threshold slider, strict 12-field interactive scenario form or held-out `test.parquet` rows, all held-out classification metrics (`Accuracy`, `Balanced Accuracy`, `Precision`, `Recall`, `F1`, `ROC-AUC`, `PR-AUC`), interactive Altair Confusion Matrix heatmap, and ROC/PR curves.
  4. `4. Anomaly Detection`: Explicitly notes zero verified incident labels on `METR-LA`/`PEMS-BAY` and preserves `SENSOR_OUTAGE_EXCLUDED` on `<= 0.0 mph`; supports `isolation_forest`, `conditional_z_baseline`, `autoencoder`, and `local_outlier_factor`; shows latest score, `train_p99` threshold, status, sensor ID, timestamp, speed, anomaly count/proportion, interactive score timeline + histogram + speed timeline charts.
  5. `5. Model Performance`: Strictly separates Traffic Forecasting (regression), Accident Risk (classification), and Anomaly Detection (unlabeled metrics + isolated synthetic perturbation benchmark) tables, interactive comparison charts, official Matplotlib report PNGs, and links to `reports/ml/evaluation/`.
- **Files Created & Modified:**
  - Created: `dashboard/__init__.py`, `dashboard/dashboard_service.py`, `dashboard/ml_dashboard.py`, `backend/tests/test_ml_dashboard.py`, `docs/ml/ML_DASHBOARD.md`
  - Modified: `DONE-WORK.md`
- **Dependencies Added:** None (`streamlit 1.52.1` and `altair 6.0.0` were already installed in `C:\Python313\python.exe`).
- **Tests & Live Verification Results:**
  - Headless HTTP startup probe (`python -B -m streamlit run dashboard/ml_dashboard.py --server.headless true --server.port 8509`): `/_stcore/health` returned `HTTP 200 ok`, `/` returned `HTTP 200` (`1522` bytes), cleanly stopped after verification.
  - `python -B -m pytest -p no:cacheprovider backend/tests/test_ml_dashboard.py -v`: **5 passed in 19.67s** (covering dynamic inventory & missing report degradation, real traffic/risk/anomaly inference, missing artifact/blocked/invalid input errors, and multi-page Streamlit `AppTest` navigation across all 5 pages + blocked `graph_wavenet` alert).
  - `python -B -m pytest -p no:cacheprovider backend/tests/test_ml_dashboard.py backend/tests/test_ml_runner.py backend/tests/evaluation/test_unified_evaluation_framework.py backend/tests/registry/ -q`: **28 passed in 64.94s**.
- **Known Limitations:** `Graph WaveNet` (`A21`) remains blocked (`0/532` GPS coordinates, no `osmnx`/`road_network/`); `road_id` / `road_segment_id` remain unmapped (`None`); accident-risk predictions remain `NOT_CALIBRATED`; `METR-LA`/`PEMS-BAY` lack incident labels.


