# ROADGUARD A30 — Traffic Anomaly Detection Models

**Status:** Completed (Models Implemented, Trained, Thresholded & Benchmarked; Detailed Unsupervised Evaluation in A31)
**Modules:** `backend/app/ml/anomaly/{features.py,models.py}`, `training/anomaly/train_anomaly_models.py`
**Datasets Used (Strictly Independent):** A17 chronological splits from `traffic_harmonized.parquet` for `metr_la` (`207` sensors; valid obs `4,611,750` train / `660,000` val / `1,247,252` test) and `pems_bay` (`325` sensors; valid obs `11,856,153` train / `1,693,443` val / `3,387,583` test).

---

## 1. Input Features & Leakage Controls

Reusing A17 split panels (`load_prepared_splits`) while strictly adhering to A29 constraints:
- **Zero-Outage Quarantine:** All `0.0 mph` readings and NaNs (`171,733` test readings in `metr_la`, `217` in `pems_bay`) are isolated via `valid_mask` (`SENSOR_OUTAGE_EXCLUDED`) before feature scaling or anomaly scoring. Outage-recovery jumps (`0.0 -> 60.0 mph`) are zero-gated via `clean_transition`.
- **Gap / DST Integrity:** Step intervals `!= 5 min` (including `PEMS-BAY` `2017-03-12 01:55 -> 03:00`) reset `clean_speed_change` and persistent disruption streaks.
- **10 Leakage-Free Features (`ANOMALY_FEATURE_NAMES`, normalized solely on `train`):**
  1. `traffic_speed_z` — Z-score of valid observed speed (`mph`)
  2. `clean_speed_change_z` — 5-minute delta (`speed[t] - speed[t-1]` only on valid contiguous 5-min steps)
  3. `local_rolling_zscore_z` — `(speed[t] - speed_rolling_mean_lag1) / max(speed_rolling_std_lag1, 1.5)`
  4. `conditional_hour_zscore_z` — deviation relative to per-sensor `(hour_of_day x is_weekend)` train median/MAD (prevents flagging predictable weekday rush-hour patterns)
  5. `rolling_std_z` — 60-minute backward volatility prior to `t`
  6. `prev_speed_change_z` — prior 5-minute step change (`t-1` minus `t-2`)
  7–10. `hour_sin`, `hour_cos`, `is_weekend`, `is_rush_hour`.

---

## 2. Models Investigated, Implemented, and Excluded

| Model | Implemented & Trained | Score Definition (Higher = More Anomalous) | Reproducible Threshold Method (`train` Only) | Computational Notes |
|---|---|---|---|---|
| **Conditional Robust Z-Score (`conditional_z_baseline`)** | **Yes** (Interpretable reference) | Max one-sided standardized slowdown across `conditional_hour_zscore`, `local_rolling_zscore`, and `clean_speed_change` | `train` `99.0th` percentile (`metr_la`: `4.8901`, `pems_bay`: `4.1191`) | Sub-second fit & full-split inference (`< 0.3s`); tabular formula, no serialized ML binary |
| **Isolation Forest (`isolation_forest`)** | **Yes (Trained & Saved)** | Negated `sklearn.ensemble.IsolationForest.score_samples(X)` (shorter tree path = higher score) | `train` `99.0th` percentile (`metr_la`: `0.6203`, `pems_bay`: `0.6345`) | `n_estimators=100`, `max_samples=256`, `max_train_samples=150,000`; `1.1s` fit, scores millions in `5–13s`, `~1.1 MB` artifact |
| **Local Outlier Factor (`local_outlier_factor`)** | **Yes (`novelty=True`)** | Negated `sklearn.neighbors.LocalOutlierFactor.score_samples(X)` (sparse k-NN density = higher score) | `train` ref `99.0th` percentile (`metr_la`: `1.6322`, `pems_bay`: `1.6442`) | `n_neighbors=20`, subsampled `10,000` ref index & `100,000` strided eval cap due to $O(N_{\text{ref}} \cdot N_{\text{eval}})$ CPU cost (`15–18s` per `100k` evals); `2.155 MB` artifact |
| **Dense Autoencoder (`autoencoder`)** | **Yes (Trained & Saved)** | Reconstruction MSE `mean((X - X_hat)^2)` from `10 -> 16 -> 4 -> 16 -> 10` MLP (`relu`/`linear`) | `train` `99.0th` percentile (`metr_la`: `0.7674`, `pems_bay`: `1.1254`) | EarlyStopping `patience=2` (`8` epochs max, `150,000` train samples); `2.8s` train, fastest neural test inference (`0.59s–1.48s`), tiny `0.037 MB` `.keras` binary |
| **LSTM Autoencoder** | **Investigated & Excluded** | — | — | Deliberately excluded: sliding `12`-step 3D sequence tensors across `~24M` windows require heavy CPU RNN unrolling and replicate the lag/rolling context already represented in `ANOMALY_FEATURE_NAMES` & A23 LSTM |

---

## 3. Cross-Dataset Empirical Comparison (No Ground-Truth Incident Labels)

> Because `METR-LA` and `PEMS-BAY` contain zero ground-truth crash/incident labels, classification accuracy and precision are **not claimed**. Instead, models are compared on split flag stability (`train p99 ~1%` $\to$ `val`/`test`), compute efficiency, and separation between abrupt shock slowdowns vs. normal recurring rush-hour traffic.

| Dataset | Model | Train (s) | Val+Test Infer (s) | Test Samples Scored | Train `p99` Th | Val Flag (%) | Test Flag (%) | Abrupt Drop / `-3σ` Flag (%) | Expected Rush Flag (%) | `<25 mph` Flag (%) | Persist Disruptions (`>=3` steps) | Artifact (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `METR-LA` | `conditional_z_baseline` | 0.007 | 0.074 | 1,247,252 | 4.8901 | 1.334% | 1.298% | 17.834% | 0.139% | 12.550% | 8,529 | 0.000 |
| `METR-LA` | **`isolation_forest`** | 1.067 | 5.108 | 1,247,252 | 0.6203 | 1.113% | 1.156% | **14.933%** | **0.226%** | 11.329% | 4,571 | 1.123 |
| `METR-LA` | `local_outlier_factor` | 1.485 | 15.157 | 100,000* | 1.6322 | 1.849% | 1.106% | 3.611% | 1.350% | 0.695% | — | 2.155 |
| `METR-LA` | `autoencoder` | 2.763 | **0.592** | 1,247,252 | 0.7674 | 1.105% | 1.040% | 9.050% | 1.135% | 3.029% | 2,558 | **0.037** |
| `PEMS-BAY` | `conditional_z_baseline` | 0.009 | 0.253 | 3,387,583 | 4.1191 | 1.340% | 1.376% | 29.359% | 0.283% | 12.207% | 25,064 | 0.000 |
| `PEMS-BAY` | **`isolation_forest`** | 1.328 | 12.726 | 3,387,583 | 0.6345 | 1.370% | 1.181% | **18.202%** | **0.707%** | **15.019%** | 18,171 | 1.083 |
| `PEMS-BAY` | `local_outlier_factor` | 1.790 | 17.722 | 100,000* | 1.6442 | 1.567% | 1.747% | 9.053% | 1.479% | 8.138% | — | 2.155 |
| `PEMS-BAY` | `autoencoder` | 2.785 | **1.483** | 3,387,583 | 1.1254 | 1.333% | 1.260% | 12.989% | 1.552% | 12.601% | 19,800 | **0.037** |

*\*LOF evaluated on 100,000 strided observations due to $O(N_{\text{ref}} \cdot N_{\text{eval}})$ k-NN scaling bottleneck.*

---

## 4. Model Comparison Findings & Selection for A31

1. **`Isolation Forest` (Recommended Primary Model for A31):**
   - Achieves clean split tail stability (`1.11% -> 1.16%` on METR-LA, `1.37% -> 1.18%` on PEMS-BAY), strong abrupt-slowdown sensitivity (`14.9%` / `18.2%` flagged) with very low expected rush-hour noise (`0.23%` / `0.71%`), compact `.joblib` binaries (`1.1 MB`), and zero deep-learning runtime dependencies.
2. **`Dense Autoencoder` (Strong Secondary Neural Model for A31):**
   - Fastest batch vectorized inference (`0.59s` / `1.48s` across millions of rows) and smallest artifact (`0.037 MB`), though symmetric reconstruction MSE reacts slightly more to multi-feature volatility during rush hours (`1.14%–1.55%` expected-rush flag rate) and lower `<25 mph` sensitivity on METR-LA (`3.03%`).
3. **`Conditional Robust Z-Baseline`:**
   - Serves as an immediate interpretable signed-drop reference (`17.8%` / `29.4%` abrupt drop flagging, `< 0.3%` expected rush-hour false alarm rate).
4. **`Local Outlier Factor (novelty=True)` (Not Recommended for Production):**
   - Severely bottlenecked by k-NN distance queries (`15–18s` per `100k` rows even with only `10k` reference neighbors), poorest abrupt-slowdown capture (`3.61%` on METR-LA), and unstable val/test tail rates (`1.85% -> 1.11%`).

---

## 5. Artifact & Visualization Locations
- Saved models & configs: `models/anomaly/{metr_la,pems_bay}/{baseline_stats.npz,feature_schema.json,{isolation_forest,local_outlier_factor,autoencoder}/*}`
- Comparison reports: `reports/anomaly/anomaly_models_comparison.{json,csv,md}`
- Score distribution plots: `reports/anomaly/plots/anomaly_scores_{metr_la,pems_bay}.png`

## 6. Limitations
- Unlabeled anomaly datasets cannot verify incident detection precision or recall against ground truth; A31 evaluation must benchmark synthetic shock/drop injection sensitivity, temporal continuity stability, and correlation with A23 forecast residuals.
- Anomaly scores from Isolation Forest (`-log path length`), LOF (`-density ratio`), and Autoencoder (`MSE`) are on incompatible scales and can only be compared after thresholding or rank/percentile normalization.
