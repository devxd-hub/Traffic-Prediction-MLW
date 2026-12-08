# ROADGUARD A24 — Accident Risk Prediction Target Specification

**Status:** Completed (Target & Schema Defined; Prepared in A25)
**Target Module:** `backend/app/ml/accident_risk/`
**Related Pipeline Stages:** A4–A8 Preprocessing (`backend/app/data/preprocessing/`), A14–A16 Road Network (`backend/app/ml/traffic/`), A17–A23 Traffic Speed Forecasting

---

## 1. Comprehensive Audit of Available Datasets

Every dataset present in `datasets/raw/` and `datasets/processed/` was inspected directly to establish its true spatial resolution, temporal granularity, target labels, and compatibility with accident-risk modelling.

| Dataset / Family | Geographical Coverage | Time Period | Spatial Resolution | Temporal Resolution | Size & Structure | Target / Outcome Fields | Key Limitations & Compatibility |
|---|---|---|---|---|---|---|---|
| `dataset_traffic_accident_prediction1.csv` | Unspecified (synthetic / survey-like tabular records) | Unspecified (no calendar dates; `Time_of_Day` buckets only) | Abstract scenario (`Road_Type`: Highway, City Road, Rural Road, Mountain Road) — **zero GPS coords or road IDs** | Coarse categorical (`Morning`, `Afternoon`, `Evening`, `Night`) | `840` raw rows (`14` cols); `784` unique labeled rows after quarantining `42` missing targets & `14` exact duplicates | `Accident` (`0.0`: `550`, `1.0`: `234`, `NaN`: `42`), `Accident_Severity` (`Low`, `Moderate`, `High`, `NaN`) | **Primary usable supervised dataset.** Contains `24` `Speed_Limit` outliers (`178–213`), `759/798` non-null raw rows with `Driver_Experience > Driver_Age - 14`, `42` nulls/col (`5%`). **`Accident_Severity` appears on `Accident=0.0` rows too (`527` non-null on `0.0`)** $\implies$ must NEVER be used as an input feature and is unreliable as a standalone severity target. |
| `road-accidents-2024-cities-*.csv` (3 city tables) | India (`50` major cities; enriched with city centroid lat/lon in A7) | Annual (`2023`–`2024`) | City polygon/centroid (`latitude`, `longitude`) — **not road segments** | Annual total (`1` summary row per city per table) | `51` raw rows (`50` cities + `1` `Total` summary row) each | Aggregate positive crash/fatality/injury counts (`2023` & `2024`) and city violation/mode fatality breakdowns | **No negative (no-accident) records**, no weather/time-of-day/traffic-density attributes, annual totals only. Cannot be row-joined to `dataset_traffic_accident_prediction1.csv`. Retained separately as a **macro city reference profile**. |
| `road-accidents-2024-states-*.csv` (2 state tables) | India (`37` states & UTs) | Annual (`2020`–`2024`) | State centroid (`latitude`, `longitude`) | Annual totals (`2020–2024`) | `39` raw rows (`37` states/UTs + `2` summary rows) each | Annual state accidents & fatalities + state rankings | Macro state annual counts only; no road-segment, temporal, weather, or negative records. |
| Other `road-accidents-2024-*.csv` & `registrations-density-2014-24.csv` (7 national tables) | India (National aggregate) | Annual (`2014–2024` or `2023–2024`) | National total (zero sub-national coordinates) | Annual | `5`–`20` raw rows per table (`2`–`10` non-summary rows) | Breakdowns by collision type, violation, safety device, license, road-user, vehicle density | Purely aggregate macro policy statistics; unsuitable for record-level supervised ML training. |
| `METR-LA.csv` & `PEMS-BAY.csv` (`traffic_harmonized.parquet`) | Los Angeles (`207` loop detectors) & SF Bay Area (`325` sensors) | `2012-03`–`2012-06` (`METR-LA`); `2017-01`–`2017-06` (`PEMS-BAY`) | Point highway sensors (**`0/532` GPS coordinates available**) | `5-minute` continuous speed timeseries | `34,272` & `52,116` timestamps (`7.09M` & `16.93M` sensor-steps) | Continuous `traffic_speed` (`mph`) only — **zero accident labels** | **Incompatible with supervised accident-risk fusion.** Different years/geographies from all accident tables and zero crash annotations. |
| Road Graph (`A14–A16`, `datasets/processed/road_network/`) | Configurable OSMnx regions | Static OpenStreetMap snapshot | Directed road segments & intersections | Static geometry/topology | **Not yet extracted on disk** (`graph_exists = False`; `osmnx` not installed) | Structural network attributes only | No accident records map to road segments (`0` geocoded accidents, `0` geocoded sensors). |

---

## 2. Conceptual Distinction of Risk Targets

To maintain scientific precision and avoid misleading safety claims, ROADGUARD separates four distinct concepts:

1. **Relative Risk Score (Event-Context Risk Propensity, `[0.0, 1.0]`):**
   A bounded continuous model score $s(x) \in [0, 1]$ ranking how strongly a set of road-environment, weather, traffic-density, speed-limit, and driver/vehicle scenario attributes resembles historical accident-positive records versus accident-negative records inside the training distribution. **This measures relative ranking / propensity — NOT calibrated real-world probability per trip or per road-km.**
2. **True Accident Probability within a Defined Time-Space Window:**
   $P(\text{accident on road segment } e \text{ in } [t, t+\Delta t] \mid X_t)$. **Cannot be estimated reliably** from current repository datasets because (a) no longitudinally sampled road-segment exposure records exist, (b) `dataset_traffic_accident_prediction1.csv` has a `29.85%` positive base rate (`234 / 784`), which reflects dataset sampling composition rather than true per-mile crash incidence rates, and (c) Indian city tables lack non-accident intervals and exposure traffic counts per street.
3. **Risk Category (`LOW`, `MODERATE`, `HIGH`):**
   A discrete operational tier deterministically derived from the predicted Relative Risk Score ($< 0.30$ $\to$ `LOW`, $[0.30, 0.60)$ $\to$ `MODERATE`, $\ge 0.60$ $\to$ `HIGH`) for UI triage/alerts, clearly labeled as a relative tier heuristic.
4. **Accident Severity (`Low`, `Moderate`, `High`):**
   Conditional injury/damage severity given a crash has occurred. **Explicitly NOT selected as the A24 prediction target** because in `dataset_traffic_accident_prediction1.csv`, `Accident_Severity` is populated on **`527` non-null rows where `Accident = 0.0`** (`53` High, `157` Moderate, `317` Low), indicating synthetic/ambiguous severity coding, and because `Accident_Severity` is an outcome attribute rather than a pre-crash predictor.

---

## 3. Selected Prediction Objective & Formal Definition

ROADGUARD selects **Context-Based Binary Accident Occurrence / Relative Road-Context Risk Scoring** derived strictly from `dataset_traffic_accident_prediction1.csv`:

| Specification Item | Definition |
|---|---|
| **Prediction Target** | Binary supervised label `accident_risk_label` $\in \{0, 1\}$ (mapped identically from non-null, deduplicated `Accident`: `1` = accident occurrence recorded, `0` = no accident recorded). Primary inference output is a **Relative Risk Score** $\in [0.0, 1.0]$ plus optional **Relative Risk Tier** (`LOW` / `MODERATE` / `HIGH`). |
| **Prediction Horizon** | **Condition-Based Scenario Snapshot (No fixed future time offset $t + H$).** Predictions condition on the active environment/road/traffic/driver context window represented by `Time_of_Day` (`Morning`, `Afternoon`, `Evening`, `Night`). |
| **Geographical Unit** | **Road Context Profile** (`Road_Type` + environmental/traffic conditions), **NOT** individual road segments or latitude/longitude coordinates. Regional Indian city annual crash burden (`indian_city_annual_risk_profile`, `50` cities) is preserved strictly separately for descriptive regional context only. |
| **Temporal Unit** | Discrete `Time_of_Day` bucket (`Morning`, `Afternoon`, `Evening`, `Night`) encoded with A6 cyclical transforms (`time_of_day_approx_hour`, `time_of_day_sin`, `time_of_day_cos`, `is_rush_hour_estimate`). |
| **Required Input Features** | Verified pre-prediction scenario attributes (`11` raw input columns + missingness/engineered non-outcome transforms, strictly **excluding** `Accident_Severity` and `Accident_Severity_was_missing`): `Weather`, `Road_Type`, `Time_of_Day`, `Traffic_Density`, `Speed_Limit`, `Number_of_Vehicles`, `Driver_Alcohol`, `Road_Condition`, `Vehicle_Type`, `Driver_Age`, `Driver_Experience`, `Road_Light_Condition` (+ derived missingness flags & physical interaction features). *Note: operational deployments without driver-level telemetry must note whether driver fields (`Driver_Alcohol`, `Driver_Age`, `Driver_Experience`) are optional/unknown or restricted to road-environment scenarios.* |
| **Expected Model Output** | Continuous relative risk score $s \in [0.0, 1.0]$, deterministic relative risk tier (`LOW` / `MODERATE` / `HIGH`), binary predicted class $\hat{y}$, metadata disclaimers noting dataset base prevalence (`29.85%`), and feature attributions. |
| **Evaluation Requirements** | Evaluate on stratified held-out `test` split (`15%`, strictly disjoint from `train`/`val`, fit imputation/scalers strictly on `train` split): **ROC-AUC**, **PR-AUC (Average Precision)**, **Brier Score** (calibration diagnostics within the held-out dataset distribution), **F1-score**, **Precision / Recall** for class `1`, confusion matrix, and comparison against stratified dummy/majority baseline. |

---

## 4. What Cannot Be Predicted Reliably With Current Datasets

The following capabilities **CANNOT** be claimed or implemented reliably until new verified data is ingested:
1. **Road-Segment-Level Real-Time Crash Probability:** No accident dataset has street IDs or GPS coordinates, and `METR-LA`/`PEMS-BAY` traffic speeds have neither GPS coordinates nor accident labels.
2. **Real-Time Traffic-Speed-Driven Crash Forecasting ($t + 15\text{min}$):** Speed timeseries (`2012` LA, `2017` Bay Area) cannot be joined to the unlabeled-region `dataset_traffic_accident_prediction1.csv` or `2023–2024` Indian city annual totals.
3. **Epidemiological / Absolute Crash Probability (`accidents / million VKT`):** Missing traffic volume exposure denominators and missing true negative street-hour non-crash counts make absolute incidence estimation impossible.
4. **Reliable Post-Crash Injury/Fatality Severity Classification:** `Accident_Severity` is present on negative `Accident=0` records in the tabular dataset and exists only at city/national annual summary granularity in the Indian tables.
5. **Definitive Road Safety Certification:** All outputs are statistical risk indicators bounded by a `784`-row synthetic-like tabular sample and must never be presented as definitive safety guarantees.
