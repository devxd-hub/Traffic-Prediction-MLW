# ROADGUARD A31 — Traffic Anomaly Evaluation Report

**Status:** Completed (Unlabeled Real-World Audit, False-Positive Inspection & Separated Synthetic Benchmarks)
**Modules:** `backend/app/ml/anomaly/evaluation.py`, `training/anomaly/evaluate_anomaly_models.py`
**Evaluation Datasets:** Held-out `test` splits from `traffic_harmonized.parquet` (`metr_la`: `1,247,252` valid test obs across `207` sensors; `pems_bay`: `3,387,583` valid test obs across `325` sensors). All thresholds & baselines fit strictly on `train`.

---

## 1. Label Availability Audit (Supervised Evaluation Blocked)

Direct inspection (`audit_anomaly_labels()`) confirms **labelled evaluation against confirmed incidents is NOT possible**:
- `METR-LA` (`2012-03`–`2012-06`) and `PEMS-BAY` (`2017-01`–`2017-06`) contain continuous `traffic_speed` and `0.0` detector dropouts only — zero verified accident, road-closure, or congestion incident labels exist.
- All tabular accident datasets in `datasets/raw/` belong to unmatched years/regions or un-dated synthetic snapshots (`dataset_traffic_accident_prediction1.csv`).
- **Unsupported Metrics Explicitly Omitted:** Real-world crash `Precision`, `Recall`, `F1-score`, `Confusion Matrix`, and `Detection Delay vs. Crash` are **not reported** on unlabelled data.

---

## 2. Unlabeled Real-World Evaluation (`test` Split)

### 2.1 Consistency, Temporal Stability & False-Positive Attribution

| Dataset | Model | Test Flag (%) | Early vs. Late Half (%) | Rush vs. Off-Peak (%) | Weekday vs. Weekend (%) | Sensor Med / Max (%) | Slowdown + Drop Cause Share (%) | Benign Steady `>=55 mph` FP (%) |
|---|---|---:|---|---|---|---|---:|---:|
| `METR-LA` | `conditional_z_baseline` | `1.2979%` | `1.3534 / 1.2369` | `1.5865 / 1.1518` | `1.1476 / 1.7016` | `0.662 / 8.507` | **`100.00%`** | **`0.00%`** |
| `METR-LA` | **`isolation_forest`** | `1.1558%` | `1.0708 / 1.2492` | `1.4706 / 0.9965` | `0.9498 / 1.9598` | `0.695 / 8.068` | **`96.72%`** | **`0.00%`** |
| `METR-LA` | `autoencoder` | `1.0402%` | `0.9488 / 1.1407` | `1.6089 / 0.7523` | — | `0.697 / 12.708` | `71.54%` | **`7.43%`** |
| `PEMS-BAY` | `conditional_z_baseline` | `1.3760%` | `1.1475 / 1.6045` | `1.8826 / 1.1238` | — | `0.787 / 17.642` | `98.65%` | **`0.00%`** |
| `PEMS-BAY` | **`isolation_forest`** | `1.1806%` | `1.1014 / 1.2598` | `1.8447 / 0.8500` | `1.4049 / 0.5932` | **`0.796 / 8.855`** | `85.64%` | **`0.01%`** |
| `PEMS-BAY` | `autoencoder` | `1.2596%` | `1.1578 / 1.3615` | `2.0766 / 0.8530` | — | `0.710 / 12.059` | `62.18%` | **`6.75%`** |

### 2.2 Threshold Sensitivity (`train` Quantiles Evaluated on `test` for `isolation_forest`)

| Dataset | `p98.5` Flag % (Disruptions) | **`p99.0` Selected** Flag % (Disruptions) | `p99.5` Flag % (Disruptions) | `p99.9` Flag % (Disruptions) |
|---|---:|---:|---:|---:|
| `METR-LA` | `1.7925%` (`8,142`) | **`1.1558%`** (`4,571`) | `0.5284%` (`1,623`) | `0.0835%` (`73`) |
| `PEMS-BAY` | `1.7052%` (`28,393`) | **`1.1806%`** (`18,172`) | `0.5992%` (`8,290`) | `0.1328%` (`1,380`) |

### 2.3 Representative Detections & Sensor Alert Skew Audit
- **Highest-Flagging Sensors Are High-Variance Corridors:** On `METR-LA`, the top-alerting sensor (`717472`, `8.068%` flag rate) has `speed_std = 22.96 mph` and `13.39%` loop outages; on `PEMS-BAY`, top sensor `400073` (`8.855%` flag rate) has `speed_std = 15.26 mph`, whereas median sensors sit at `0.695%` (LA) and `0.796%` (Bay Area).
- **Real Extreme Detections Confirmed (`isolation_forest`):**
  - `METR-LA`: `2012-06-17 20:00:00` sensor `717489` (`14.25 mph`, clean 5-min drop **`-22.19 mph`**, `cond_z = -28.04`, score `0.7566`); `2012-06-24 01:40:00` sensor `716339` (`8.00 mph`, drop **`-37.33 mph`**, `cond_z = -38.44`).
  - `PEMS-BAY`: `2017-06-04 21:50:00` sensor `400280` (`8.90 mph`, drop `-9.50 mph`, `cond_z = -39.40`, score `0.7752`).
- **False-Positive Audit Finding:**
  - `0` loop-detector `0.0 mph` outages were flagged as traffic anomalies across all models (`SENSOR_OUTAGE_EXCLUDED` verified).
  - Dense `autoencoder` flags **`7.43%` (`METR-LA`) and `6.75%` (`PEMS-BAY`) benign steady free-flow (`>= 55 mph`, `< 3 mph` step delta)** intervals as anomalous due to multi-feature cyclical boundary MSE, whereas `isolation_forest` exhibits near-zero benign free-flow false positives (`0.00%` LA, `0.01%` Bay).

---

## 3. Controlled Synthetic Perturbation Benchmarks *(Strictly Separated from Real Evaluation)*

> **Notice:** Synthetic injections measure sensitivity on controlled test perturbations and **never represent real-world incident accuracy**.

Perturbations injected onto clean `>58 mph` test trajectories with engineered lags/rolling features recomputed cleanly:
- **Scenarios:** Unperturbed Control (`5` steps), Abrupt Single-Step Drop (`-25 mph` at `t=60`), Sustained Disruption Ramp (`-24 mph` held for `6` steps), and `0.0 mph` Loop-Detector Outage Negative Control (`3` steps).

| Dataset | Model | Control False Alarms (`0/5`) | Abrupt `-25 mph` Ratio & Detected | Sustained Ramp Flags (`of 6`) / Disr Triggered | `0.0 mph` Outage False Alarms |
|---|---|---|---|---|---:|
| `METR-LA` | `conditional_z_baseline` | `0` | `17.56x` (`True`) | **`6 / 6`** (`True`, `delay = 3 steps`) | **`0`** |
| `METR-LA` | `isolation_forest` | `0` | `1.41x` (`True`) | `2 / 6` (`False` — decays once speed plateaus) | **`0`** |
| `METR-LA` | `autoencoder` | `0` | `1.01x` (`False`) | `2 / 6` (`False`) | **`0`** |
| `METR-LA` | `local_outlier_factor` | **`3` false alarms** | `1.03x` (`True`) | `1 / 6` (`False`) | **`0`** |
| `PEMS-BAY` | `conditional_z_baseline` | `0` | `12.23x` (`True`) | `3 / 6` (`False` non-consecutive) | **`0`** |
| `PEMS-BAY` | `isolation_forest` | `0` | `1.42x` (`True`) | `2 / 6` (`False`) | **`0`** |
| `PEMS-BAY` | `autoencoder` | `0` | `10.10x` (`True`) | `5 / 6` (`True`, `delay = 4 steps`) | **`0`** |
| `PEMS-BAY` | `local_outlier_factor` | `0` | `2.76x` (`True`) | `2 / 6` (`False`) | **`0`** |

### Key Synthetic Finding (Plateau Decay Behavior)
When speed plunges abruptly (`-24 mph`) and **holds flat** at depressed speeds, step-change returns to `0.0` and local rolling mean catches up after `2–3` steps (`isolation_forest` flags steps `1–2` strongly, then scores decay below `p99`). By contrast, `conditional_z_baseline` continues flagging the depressed plateau via `conditional_hour_zscore`. Combining `isolation_forest` with a conditional slowdown guardrail in future operational serving addresses flat plateau blind spots cleanly.

---

## 4. Final Model Selection Decision for ROADGUARD

- **Selected Model:** **`isolation_forest`** (`models/anomaly/{metr_la,pems_bay}/isolation_forest/model.joblib`), paired with **`conditional_z_baseline`** as an interpretable companion check for flat sustained plateaus.
- **Rejected Models:**
  - `local_outlier_factor`: Suffered `3/5` control false alarms on LA, weak real-world abrupt-drop sensitivity, and unacceptable $O(N_{\text{ref}} \cdot N_{\text{eval}})$ k-NN runtime (`15–18s` per `100k` slice).
  - `autoencoder`: Missed `METR-LA` synthetic `-25 mph` abrupt drop at `train p99` threshold (`0.6031 < 0.7674`) and exhibited high `6.75%–7.43%` benign free-flow false alarms on real data.

---

## 5. Generated Reports & Plots
- Structured reports: `reports/anomaly/evaluation/{a31_evaluation_report.json,model_comparison_a31.csv,threshold_sensitivity.csv,evaluation_summary.md}`
- Plots (`reports/anomaly/evaluation/plots/`): `temporal_stability_flag_rates.png`, `false_positive_cause_breakdown.png`, `synthetic_perturbation_scores.png`.
