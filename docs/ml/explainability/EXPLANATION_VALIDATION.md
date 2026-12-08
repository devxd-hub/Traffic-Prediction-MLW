# ROADGUARD — Explanation Validation Report (A35)

**Task:** Master Taskbook **A35 — Explanation Validation**  
**Validation Module:** `backend/app/explainability/validation.py`  
**Empirical Runner & Results:** `training/explainability/validate_explanations.py` $\to$ `reports/explainability/explanation_validation_results.json`  
**Verification Tests:** `backend/tests/explainability/test_a35_explanation_validation.py`

---

## 1. Validation Scope & Methodology

Validation was executed empirically against all **5 trained and A33-supported model families** without fabricating causal claims or graph attributions (`A34` remains `NOT APPLICABLE / BLOCKED ON A21`):

1. **Traffic Speed Forecasting:** `traffic_xgboost` (`metr_la` & `pems_bay`; `15m`, `30m`, `60m` horizons; `shap.TreeExplainer` in `mph`).
2. **Accident Risk Classification:** `accident_risk_logistic_regression` (A27 selected primary, `shap.LinearExplainer` in `log_odds`) plus global cross-model auditing against `accident_risk_random_forest` (`class_1_score`) and `accident_risk_xgboost` (`log_odds`).
3. **Traffic Anomaly Detection:** `anomaly_isolation_forest` (`metr_la` & `pems_bay`; `shap.TreeExplainer` in `mean_isolation_path_depth`).

Each domain was evaluated across six programmatic checks (`backend/app/explainability/validation.py`):
- **Schema, Scope & Linkage Integrity:** `validate_global_explanation_contract`, `validate_local_explanation_contract` (`prediction_id` / `event_id` parity, `model_version` binding, exact feature naming `17`/`59`/`10`, monotonic ranking, `additivity_error`, and `NON_CAUSAL_DISCLAIMER`).
- **Determinism / Repeatability:** `check_repeatability` across `3` identical local explanation calls.
- **Train-Background Seed Stability:** Disjoint `n=300` train samples (`random_state=42` vs `random_state=99`) measured via `spearman_rank_correlation`.
- **Small Perturbation Smoothness:** `+0.5 mph` (Traffic XGBoost), `+2 km/h` `Speed_Limit` (Risk LogReg), `+0.1σ` `traffic_speed_z` (Anomaly IsolationForest).
- **Controlled Regime & Missing-Value Stress:** Free-flow vs `-25 mph` drop and `0.0 mph` sensor dropout (Traffic); `Clear/Daylight/Alcohol=0` vs `Foggy/Night/Alcohol=1`, isolated `Alcohol 0->1`, and `Weather=None` missing policy (Risk); `-4σ / -5σ` slowdown shock (Anomaly).
- **Cross-Model & Cross-Horizon Consistency:** Spearman global agreement across Risk models (`LogReg`, `RF`, `XGB`) and `15m` vs `60m` version/attribution shift (Traffic).

---

## 2. Observed Validation Results

| Domain / Model | Repeatability Max Diff | Small Perturbation Cosine / Top-5 Jaccard | Background Seed Spearman $\rho$ | Cached Local Latency | Schema & Additivity Contracts |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`traffic_xgboost`** (`metr_la` 15m) | **`0.0`** (`3/3`) | **`0.999656`** / `0.667` (`+0.5 mph`) | `0.9804 – 1.0000` (all 6 ds/horizon pairs) | **`4.649 ms`** | **PASS** (`add_err = 1.0e-5`) |
| **`accident_risk_logistic_regression`** | **`0.0`** (`3/3`) | **`0.999931`** / `1.000` (`+2 km/h`) | **`0.982408`** (`5/5` Top-5 overlap) | **`23.476 ms`** | **PASS** (`add_err = 0.0`) |
| **`anomaly_isolation_forest`** (`metr_la`) | **`0.0`** (`3/3`) | **`0.999685`** / `1.000` (`+0.1σ`) | `0.987879` (`metr_la`), `0.951515` (`pems_bay`) | **`0.887 ms`** | **PASS** (exact depth sum) |

### Key Detailed Findings

1. **Traffic Speed Forecasting (`XGBoost`):**
   - **Controlled Drop Sensitivity:** Overriding the final observation in `metr_la` (`+15m`) by `-25.0 mph` shifts predicted output by `-15.8817 mph` (`cosine = -0.85473`), flipping `traffic_speed` SHAP cleanly from **`+2.9261 mph`** to **`-11.9836 mph`**.
   - **Zero-Speed Dropout Handling:** Feeding `0.0 mph` activates `origin_is_zero = 1.0` (`SHAP = +0.4356 mph`) without producing `NaN` attributions or breaking additivity.
   - **Horizon & Model-Version Separation:** `15m` (`xgboost-3.4.1-metr_la-15min`) vs `60m` (`xgboost-3.4.1-metr_la-60min`) preserves distinct `model_version` tags and drops local attribution cosine similarity to `0.780901` (`top5_jaccard = 0.4286`) as diurnal features replace immediate speed lags.
   - **Small Perturbation Nuance:** Even at `cosine = 0.999656` (`+0.5 mph`), `top_k_jaccard` was `0.6667` because minor features near ranks 4–5 swapped order cleanly across tiny split margins.

2. **Accident Risk (`LogisticRegression` Primary vs `RF` & `XGBoost`):**
   - **Analytical Feature Attribution:** Isolating `Driver_Alcohol: 0.0 -> 1.0` shifts `Driver_Alcohol` SHAP from `-0.023487` to `+0.136651` (`delta = +0.160138` log-odds).
   - **Missing-Feature Accounting:** Passing `Weather=None` (`allow_missing_feature_values=True`) sets both `Weather_was_missing = 1.0` and `Weather_Unknown = 1.0` cleanly with `2` uncalibrated/imputation warnings, preserving exact `additivity_error = 0.0`.
   - **Honest Anomaly / Cross-Model Disagreement Found:**
     - Cross-model global agreement across all `59` features is only **moderate** between linear and tree families: `LogReg vs RF` $\rho = 0.6066$ (`2/5` Top-5 overlap) and `LogReg vs XGB` $\rho = 0.6018$ (`1/5` Top-5 overlap), whereas trees agree more closely (`RF vs XGB` $\rho = 0.8043`, `4/5` Top-5 overlap).
     - Comparing a nominal safe scenario (`Clear`/`Daylight`/`Morning`/`Age=38`/`Alcohol=0`) against a multi-hazard scenario (`Foggy`/`Night`/`Age=24`/`Exp=2`/`Alcohol=1`/`No Light`) produced an overall `output_delta = -1.0758` log-odds (`cosine = 0.0894`), because linear weights learned on noisy synthetic-origin labels (A24–A27 `ROC-AUC ~ 0.6475`) assign compensating weights across age, speed limit, and road condition. The explainer accurately reflects the model's weights—which underscores why the underlying risk score itself is **weakly predictive and uncalibrated**.

3. **Anomaly Detection (`IsolationForest`):**
   - **Shock Sensitivity:** Injecting a sudden slowdown (`traffic_speed_z = -4.0`, `clean_speed_change_z = -4.0`, `conditional_hour_zscore_z = -5.0`) shortens expected tree isolation depth by **`-5.305491` edges**, flipping `traffic_speed_z` SHAP from `+0.2236` (normal) to **`-2.2579` edges** (strong anomaly push).

---

## 3. Identified Limitations & Suppression Policy (When NOT to Display)

| Limitation / Risk | Affected Models | Mitigation / Suppression Rule |
| :--- | :--- | :--- |
| **Collinear SHAP Split on Imputation Flags** | Accident Risk (`LogReg`) | `Weather_was_missing` and `Weather_Unknown` each receive `-0.08263` log-odds on missing inputs; UI should note missing-indicator pairing rather than summing them naively as two separate physical causes. |
| **Weak / Counter-Intuitive Risk Weights** | Accident Risk (`LogReg`, `RF`, `XGB`) | Low cross-model rank correlation ($\rho \approx 0.60$) and counter-intuitive multi-factor log-odds deltas reflect noisy training labels; **never** display risk attributions as calibrated crash probabilities or safety guarantees. |
| **Small-Background Sparse Rank Variance** | Accident Risk (`59` features) | At `n=120` train samples, sparse one-hot flags lower global seed Spearman correlation to `0.9387`, vs `0.9824` at `n=300`; retain `background_sample_size >= 300` for global summaries. |
| **Subtle Top-5 Tie Swapping** | Traffic `XGBoost` | Under `+0.5 mph` jitter, rank-4/5 small attributions swap (`top5_jaccard = 0.667`) despite `0.9997` vector cosine similarity; display numeric SHAP magnitudes alongside ranks. |
| **Sensor Outage Dropouts (`0.0 mph`)** | Anomaly `IsolationForest` / Traffic | **Suppress** anomaly explanations whenever `detection_status == "SENSOR_OUTAGE_EXCLUDED"` (`ExplainabilityValidationError`); flag telemetry outage notice if explaining Traffic `origin_is_zero == 1.0`. |
| **Untrained / Excluded Architectures** | `Graph WaveNet`, `LSTM`, `Autoencoder`, `LOF` | **Never** fabricate or display explanations (`UnsupportedModelError`). |
| **No Real-World Crash Causality** | All models | Every response carries `NON_CAUSAL_DISCLAIMER`; anomaly depth attribution indicates statistical traffic deviation only, not confirmed accidents. |

---

## 4. Recommended Future Improvements
1. Group one-hot + missing-flag Shapley attributions into human-readable semantic feature groups (e.g., aggregate `Weather_*` + `Weather_was_missing`) in Group B/C UI formatting without altering raw `59`-feature additivity.
2. Replace `accident_risk` tabular training data when verified geocoded crash logs with true road exposure denominators become available (A24/A25), then re-run A35 cross-model agreement checks.
3. Implement A34 spatiotemporal & directed-edge validation only after A21 (`Graph WaveNet`) unblocks with real sensor coordinates and A14–A16 road graphs.
