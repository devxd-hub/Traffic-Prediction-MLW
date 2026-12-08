# ROADGUARD A29 — Traffic Anomaly Definition & Detection Scope

**Status:** Completed (Definition, Taxonomy & Contract Specification Only — Models Implemented in A30)
**Target Module:** `backend/app/ml/anomaly/schemas.py`
**Reusable Data Foundation:** A4–A8 (`backend/app/data/preprocessing/`), A17/A23 (`backend/app/ml/traffic/`)

---

## 1. Existing Project Audit & Available Data Assessment

Direct inspection of the repository, `DONE-WORK.md`, `datasets/processed/harmonized/`, and `backend/app/ml/traffic/` established the exact capabilities and boundaries for traffic anomaly detection:

1. **Primary Traffic Sensor Datasets (`traffic_harmonized.parquet`, `24,032,004` rows total):**
   - **`metr_la` (`METR-LA.csv`):** `207` Los Angeles highway loop detectors, `34,272` continuous 5-minute intervals (`2012-03-01 00:00:00` to `2012-06-27 23:55:00`, `7,094,304` rows). Positive speed percentiles (`> 0.0` mph): `p1=13.12`, `p5=25.62`, `p50=63.22`, `max=70.0` mph; `4.73% < 25 mph`; `8.1094%` (`575,302` readings, `25,961` transitions to `0.0`) are `0.0` loop-detector dropouts. Clean 5-minute transitions (`speed[t] > 0` and `speed[t-1] > 0`) have `0.1% / 1% / 5%` drop quantiles of **`-27.69 / -13.25 / -6.65 mph`**.
   - **`pems_bay` (`PEMS-BAY.csv`):** `325` SF Bay Area highway sensors, `52,116` 5-minute intervals (`2017-01-01 00:00:00` to `2017-06-30 23:55:00`, `16,937,700` rows; includes `1` DST clock jump `2017-03-12 01:55 -> 03:00`). Positive speeds: `p1=19.80`, `p5=40.00`, `p50=65.30`, `max=85.10` mph; `1.92% < 25 mph`; only `0.0031%` (`521` readings) `0.0` dropouts. Clean 5-minute `speed_change` quantiles `[0.1%, 1%, 5%]` are **`-13.10 / -5.50 / -2.10 mph`**.
2. **Existing Modules Available for Reuse (No Duplication in A30):**
   - **Data Loading & Paneling:** `forecasting_data.py` (`load_dataset_dataframe`, `prepare_panel_from_dataframe`, `load_prepared_splits`) and `traffic_harmonized.parquet` (already precomputes backward `speed_lag_1`, `speed_lag_2`, `speed_rolling_mean`, `speed_rolling_std`, `speed_change`, `is_rush_hour`, cyclical encodings, and `is_valid`/`quality_flag`).
   - **Expected-Behavior Predictor:** A23 `TrafficForecastEngine` (`backend/app/ml/traffic/inference.py`) generates fast expected conditional speed $\hat{y}_t$ from `XGBoost` (`15min`/`30min`/`60min` horizons), enabling prediction-residual anomaly scoring $r_t = \hat{y}_t - y_t$ alongside unsupervised local statistical detectors.
3. **Incompatible / Missing Data Sources:**
   - **Road Graph (`A14–A16`) & GPS Coordinates:** `sensor_metadata_inventory.csv` has **`0 / 532`** geocoded sensors (`road_id` and `graph_edge_id` are 100% null), and `datasets/processed/road_network/` has not been extracted. Sensor-to-road mapping is unavailable.
   - **Accident Datasets (`A24–A28`):** `dataset_traffic_accident_prediction1.csv` (`840` synthetic-like rows, no dates/coords) and `road-accidents-2024-*` (`2020–2024` Indian city/state totals) have zero temporal/spatial overlap with `2012` LA or `2017` Bay Area sensors. **Zero verified incident or crash labels exist on the traffic timeseries.**

---

## 2. Core Taxonomy: Statistical Anomaly vs. Disruption vs. Confirmed Incident

ROADGUARD enforces a strict three-way conceptual separation so that statistical outliers are never misrepresented as crashes (`AUTOMATED_DETECTOR_ALLOWED_CATEGORIES` prohibits automated models from emitting `CONFIRMED_INCIDENT`):

| Category (`EventCategory`) | Definition | Evidence Required | Allowed From Current Data (`METR-LA` / `PEMS-BAY`)? |
|---|---|---|---|
| **`STATISTICAL_ANOMALY`** | An observation or sequence that significantly deviates from a sensor's conditional expected behavior (e.g., extreme negative `speed_change`, unusually low local Z-score against backward rolling mean, or large forecast residual $\|y_t - \hat{y}_t\|$). Includes transient sensor noise or single-step spikes. | Unsupervised deviation / residual exceeds dataset-specific threshold after excluding `0.0` outages. | **Yes.** Core primary category detectable per `(dataset_id, sensor_id)`. |
| **`TRAFFIC_DISRUPTION`** *(Possible Disruption)* | A **sustained** anomalous traffic condition persisting across multiple consecutive intervals (e.g., $\ge 3$ contiguous 5-min steps = `15+` min) with unusually depressed speeds or shock-wave drops inconsistent with normal recurring rush-hour patterns. May reflect severe congestion, lane blockage, stalled vehicle, or unusual demand. | Multi-step persistence (`>= disruption_persistence_steps`) + contextual severity relative to sensor time-of-day baseline. | **Yes (as *Possible* Disruption).** Must carry explicit non-confirmed uncertainty framing. |
| **`CONFIRMED_INCIDENT`** | An independently verified real-world event (police accident report, TMC incident log, construction closure, or verified sensor-matched crash feed). | External authoritative incident feed timestamped and location-matched to the sensor/road segment. | **NO — Blocked.** Cannot be emitted automatically without verified incident labels. |
| **`SENSOR_OUTAGE_EXCLUDED`** *(Data Health Gate)* | Missing telemetry (`NaN`) or `0.0 mph` loop-detector dropout reading (`8.11%` in `METR-LA`, `0.003%` in `PEMS-BAY`). | `traffic_speed == 0.0` or non-finite value. | Isolated before scoring so detector dropouts do not trigger false disruption alerts. |

---

## 3. Monitored Variables & Detection Scope

### 3.1 Variables Monitored vs. Explicitly Unavailable
- **Monitored:** `traffic_speed` (`mph`, primary observed variable) and backward-looking derivatives already present in `traffic_harmonized.parquet` (`speed_change`, `speed_pct_change`, 60-min `speed_rolling_mean`, `speed_rolling_std`), plus optional time-of-day / rush-hour context (`hour_sin`, `hour_cos`, `is_rush_hour`, `is_weekend`) and future A30 prediction residuals from `TrafficForecastEngine`.
- **Unavailable (Do Not Fabricate):** `traffic_flow`, `traffic_volume`, `lane_occupancy`, weather observations at sensor timestamps, `verified_incident_label`, `road_id`, and `graph_edge_id`.

### 3.2 Spatial, Temporal & Context Scope Decisions
1. **Detection Granularity (Hybrid Point + Sequence Context):**
   - Requires a **60-minute backward historical context window (`12` contiguous 5-min steps)** per sensor (matching A17/A23) so local expected mean/volatility and cyclical time-of-day baselines reflect recent traffic state with zero future leakage.
   - Distinguishes isolated 1-step deviations (`STATISTICAL_ANOMALY`) from multi-step sustained slowdowns (`>= 3` consecutive 5-min steps = `15 min` $\implies$ `POSSIBLE_TRAFFIC_DISRUPTION`), filtering transient glitches.
2. **Spatial Identification:**
   - Strictly **Sensor-Level (`dataset_id`, `sensor_id`, `sensor_index`)** (`207` METR-LA sensors, `325` PEMS-BAY sensors). `road_id` stays explicitly `None`. No spatial neighbor aggregation across sensors because no verified road graph or GPS coordinates exist (`A21` blocker).
3. **Dataset Independence:**
   - Because `METR-LA` (`5%` clean drop `-6.65 mph`, local Z-score `1%` = `-5.77`) has much higher variance than `PEMS-BAY` (`5%` clean drop `-2.10 mph`, local Z-score `1%` = `-3.57`), thresholds and baselines must be fit **independently per `dataset_id` (and per sensor where appropriate)** using strictly historical/training splits without peeking at test evaluation intervals.
4. **Temporal Integrity:**
   - Discrete `5-minute` (`300s`) sampling; step transitions across timestamp gaps > 5 min (e.g., `PEMS-BAY` `2017-03-12 01:55 -> 03:00` DST jump) must reset lag differencing and persistence streaks so calendar jumps are not misclassified as abrupt drops.

---

## 4. Standardized Output Semantics (`AnomalyOutputContract`)

- **`anomaly_score`:** Continuous scalar measuring how extreme the sensor observation or sequence deviates from expected conditional behavior (e.g., robust modified Z-score, Isolation Forest decision extremeness, or signed residual drop `expected - observed`). **Explicitly NOT an accident probability or injury risk.**
- **`detection_threshold`:** Quantile or statistical tail threshold (e.g., `1st` / `0.5th` percentile or $k$-sigma cutoff calibrated on clean `train`/`val` behavior) separating `NORMAL` from anomalous observations.
- **`observation_status`:** Enum in `{NORMAL, STATISTICAL_ANOMALY, POSSIBLE_TRAFFIC_DISRUPTION, SENSOR_OUTAGE_EXCLUDED}`.
- **`detection_confidence`:** Fixed to `None` (`confidence_note`: *"No ground-truth incident labels exist in METR-LA/PEMS-BAY..."*) — probabilistic precision/recall confidence cannot be claimed without labeled ground-truth events.

---

## 5. Limitations, Assumptions & Recommendations for A30

### Key Assumptions & Limitations
- Unlabeled time-series evaluation means true false-alarm rates vs. real-world crashes cannot be measured directly on `METR-LA`/`PEMS-BAY`; evaluation in A30 must inspect anomaly prevalence stability across splits, synthetic fault/drop injection sensitivity, separation from `0.0` sensor outages, and residual vs. recurring rush-hour alignment.
- Recurring weekday peak congestion (e.g., predictable 8:00 AM / 5:00 PM slowdowns) should **not** always be flagged as abnormal — detectors should benchmark against **conditional expectations** (time-of-day/day-of-week baselines, A23 XGBoost forecasts, or rolling deviations) rather than only static global speed cutoffs!

### Actionable Decisions & Architecture Recommended for A30
1. **Reuse `traffic_harmonized.parquet` / A17 Splits:** Keep `metr_la` and `pems_bay` strictly separate; fit thresholds/detectors strictly on `train` split (`[0 .. train_end)`) and validate stability on `val`/`test`.
2. **Enforce Outage Filtering First:** Skip/quarantine any observation where `traffic_speed <= 0.0` or across >5-min DST/missing intervals before computing step changes or anomalies.
3. **Compare Complementary Detector Families in A30:**
   - **Detector 1 (Interpretable Statistical Baseline):** Conditional robust Z-score / abrupt negative `speed_change` against sensor-specific time-of-day (`hour` $\times$ `is_weekend`) historical quantiles.
   - **Detector 2 (Forecast-Residual Detector):** Compare A23 `TrafficForecastEngine` (`15min` XGBoost prediction) vs. actual observed speed ($r_t = \hat{y}_t - y_t$), isolating *unexpected* slowdowns beyond recurring rush-hour predictions.
   - **Detector 3 (Unsupervised Multivariate Sequence Outlier Model):** Lightweight `IsolationForest` trained on leakage-free `train` non-outage feature vectors (`speed_change`, `rolling_std`, conditional Z-score, cyclical time).
4. **Sequential Disruption Escalation Rule:** Promote single-step `STATISTICAL_ANOMALY` flags to `POSSIBLE_TRAFFIC_DISRUPTION` only when extreme negative deviation persists for $\ge 3$ consecutive valid 5-minute intervals (`15+` min).
