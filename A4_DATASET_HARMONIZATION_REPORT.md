# ROADGUARD — Dataset Audit, Feature Engineering, Harmonization & Cleanup Report

## 1. Original Datasets Inspected
All **15** primary CSV files in `datasets/raw/` (158,695,579 bytes / 151.34 MiB total) were inspected:
- **Primary Continuous Traffic Sensor Datasets (Included in Harmonized Dataset):**
  - `datasets/raw/METR-LA.csv`
  - `datasets/raw/PEMS-BAY.csv`
- **Tabular & Statistical Road Safety Datasets (Audited & Excluded from Time-Series Speed Harmonization):**
  - `datasets/raw/dataset_traffic_accident_prediction1.csv` (840 rows, 14 columns — un-timestamped accident snapshot)
  - 12 Indian 2024 road accident statistical CSVs (`road-accidents-2024-*.csv`, `road-accidents-registrations-density-2014-24.csv` — aggregate annual/multi-year city/state tables)

---

## 2. Dataset Inventory (Primary Traffic Datasets)

| Dataset | File Path | Size (Bytes) | Rows | Columns | Sensors | Time Range | Sampling Freq | Missing (NaN) | Zero Readings | Dup Timestamps / Sensor IDs |
|---|---|---:|---:|---:|---:|---|---|---|---|---|
| `METR-LA` | `datasets/raw/METR-LA.csv` | 72,836,723 | 34,272 | 208 | 207 | `2012-03-01 00:00:00` to `2012-06-27 23:55:00` | 300s (5 min) | 0 | 575,302 (8.1094%) | 0 / 0 |
| `PEMS-BAY` | `datasets/raw/PEMS-BAY.csv` | 85,770,556 | 52,116 | 326 | 325 | `2017-01-01 00:00:00` to `2017-06-30 23:55:00` | 300s (5 min, 1 DST gap of `01:05:00` on `2017-03-12`) | 0 | 521 (0.0031%) | 0 / 0 |

Full 15-dataset audit details are saved in `datasets/processed/harmonized/dataset_inventory.json`, `datasets/processed/harmonized/dataset_quality_summary.json`, and `datasets/processed/harmonized/reports/dataset_audit.md`.

---

## 3. Attribute-Level Analysis
- **Source Sensor Columns:** `Unnamed: 0` (timestamp string `YYYY-MM-DD HH:MM:SS`) and numeric sensor columns (`float64`, traffic speed in `mph` per `SENSOR_DATA_SCHEMA` in `backend/app/data/preprocessing/config.py`).
- **Value Ranges Observed:**
  - `METR-LA`: `min=0.0`, `max=70.0`, `mean=53.7190` (including zeros), `mean_nonzero=58.4597`, 0 negative values, 0 constant sensors.
  - `PEMS-BAY`: `min=0.0`, `max=85.1`, `mean=62.6196` (including zeros), `mean_nonzero=62.6215`, 0 negative values, 0 constant sensors.
- Complete 31-column attribute table with data types, units, missing %, and sources is saved in `datasets/processed/harmonized/harmonized_dataset_summary.md` and `datasets/processed/harmonized/harmonized_schema.json`.

---

## 4. Existing Preprocessing Analysis (A4–A8)
- `a4_cleaning.py` / `cleaning.py`: Cleaned `dataset_traffic_accident_prediction1.csv` (quarantined 42 null-target rows, flagged speed outliers) and stripped/separated summary rows across Indian 2024 CSVs.
- `a5_normalization.py` / `normalization.py`: Implemented `RoadguardA5Transformer` with zero-speed masking metadata for `METR-LA` and `PEMS-BAY` (`datasets/reports/a5_normalization_metadata/`).
- `a6_temporal.py` / `temporal.py`: Implemented calendar/cyclical features (`hour_sin`/`cos`, `dow_sin`/`cos`, `month_sin`/`cos`), rush hour/weekend flags, and continuity checks. Prior `a6_temporal_audits` only inspected the first 5,000 rows, missing PEMS-BAY's `2017-03-12` DST jump.
- `a7_geospatial.py` / `geospatial.py`: Enriched Indian city/state tables with WGS84 centroids and inter-city distance/Gaussian matrices.
- `a8_validation.py` / `validation.py`: Implemented blocking/warning/info gates and SHA-256 raw immutability checks.
- **Preservation:** All existing A4–A8 code and outputs remain intact and verified.

---

## 5. Existing Feature Engineering Analysis
- Tabular accident dataset had Z-score scaling, one-hot encoding, and `time_of_day_sin`/`cos` (`dataset_traffic_accident_prediction1_temporal.csv`).
- Sensor time-series (`METR-LA`, `PEMS-BAY`) lacked a unified full-scale long-format dataset, per-sensor chronological lag/rolling features, and unified quality flags (`datasets/processed/METR-LA_*.csv` were 1,000–5,000 row local previews only).

---

## 6. New Features Implemented (`harmonize_traffic.py`)
Grouped strictly by `(dataset_id, sensor_id)` sorted chronologically:
- **Identity & Graph Interface:** `dataset_id`, `source_dataset`, `source_file`, `sensor_id`, `sensor_index`, `road_id` (null), `graph_edge_id` (null).
- **Temporal & Cyclical:** `timestamp`, `sampling_interval_sec`, `hour`, `day_of_week`, `day_of_month`, `month`, `is_weekend`, `is_rush_hour`, `hour_sin`, `hour_cos`, `day_sin`, `day_cos`.
- **Leakage-Free Lag & Rolling:** `speed_lag_1`, `speed_lag_2`, `speed_rolling_mean` (`[t-12 .. t-1]`), `speed_rolling_std` (`[t-12 .. t-1]`), `speed_change`, `speed_pct_change` (`speed_lag_1 > 0`).
- **Data Quality:** `is_missing`, `is_imputed` (`False`), `is_valid`, `quality_flag` (`OK`, `ZERO_READING`, `MISSING`, `OUT_OF_RANGE`).

---

## 7. Features Rejected and Reasons
- `traffic_volume` and `traffic_flow`: Neither `METR-LA.csv` nor `PEMS-BAY.csv` contains vehicle counts, occupancy, or flow measurements.
- `sensor_latitude` / `sensor_longitude` / fabricated `road_id`: Absent from the repository; kept explicitly null in `sensor_metadata_inventory.csv` and `traffic_harmonized.*`.

---

## 8–15. Harmonized Dataset Metrics & Generated Output Inventory
- **Canonical Entity:** `ONE DATASET + ONE SENSOR + ONE TIMESTAMP`
- **Final Number of Rows:** `24,032,004` (`7,094,304` METR-LA + `16,937,700` PEMS-BAY; 0 removed, 0 imputed)
- **Final Number of Columns:** `31`
- **Unique Sensor Count per Dataset:** `207` (METR-LA) + `325` (PEMS-BAY) = `532` total
- **Sampling Frequency per Dataset:** `300s` (5 min) for both METR-LA and PEMS-BAY (original resolutions preserved)
- **Missing-Value Statistics:** `0` NaN `traffic_speed` rows; `575,823` `ZERO_READING` rows (`575,302` METR-LA + `521` PEMS-BAY); `0.0022%` initial `speed_lag_1` nulls (532 rows), `0.0044%` initial `speed_lag_2` nulls (1,064 rows), `2.3983%` `speed_pct_change` nulls (initial lags + zero denominators).
- **Actual Measured Output File Sizes:**
  - `datasets/processed/harmonized/traffic_harmonized.parquet`: **393,160,093 bytes** (**374.95 MiB**)
  - `datasets/processed/harmonized/traffic_harmonized.csv`: **4,867,190,445 bytes** (**4,641.71 MiB**)
  - `datasets/processed/harmonized/sensor_metadata_inventory.csv`: **66,371 bytes**
  - `datasets/processed/harmonized/dataset_inventory.json`: **29,973 bytes**
  - `datasets/processed/harmonized/harmonized_schema.json`: **7,538 bytes**
  - `datasets/processed/harmonized/harmonized_dataset_summary.md`: **4,896 bytes**
  - `datasets/processed/harmonized/harmonized_dataset_summary.json`: **4,443 bytes**
  - `datasets/processed/harmonized/reports/dataset_audit.md`: **3,623 bytes**
  - `datasets/processed/harmonized/dataset_quality_summary.json`: **2,953 bytes**
  - `datasets/processed/harmonized/reports/repository_cleanup_report.md`: **2,732 bytes**
  - `datasets/processed/harmonized/feature_engineering_report.md`: **1,166 bytes**

---

## 16. Sensor Metadata Availability
- Verified `532` sensors across `METR-LA.csv` and `PEMS-BAY.csv` in `datasets/processed/harmonized/sensor_metadata_inventory.csv`.
- **Gap Identified:** Sensor GPS coordinates (`latitude`, `longitude`) are not present anywhere in the repository (`metadata_status = "coordinates_unavailable_in_repository"`).

---

## 17. Road-Graph Compatibility
- `sensor_id` and `sensor_index` are preserved per `dataset_id`, strictly separated from `road_id` and `graph_edge_id` (both present as nullable string columns).
- Compatible directly with `backend/app/ml/traffic/sensor_mapping.py` (`map_sensors_to_road_network` and `align_observations_to_road_segments`) once sensor coordinate files are supplied.

---

## 18. Tests Executed and Results
Executed `python -B -m pytest -p no:cacheprovider backend/tests/preprocessing/ backend/tests/traffic/ -v`:
- **70 passed in 2.10s (0 failed)**:
  - `test_harmonize_traffic.py`: 3/3 passed (lag/rolling zero-leakage & future perturbation test, cross-dataset identical sensor ID isolation, end-to-end Parquet/CSV & metadata consistency, audit & duplicate detection).
  - Existing A4–A8 preprocessing tests (`test_a4_cleaning.py`, `test_a5_normalization.py`, `test_a6_temporal.py`, `test_a7_geospatial.py`, `test_a8_validation.py`, `test_preprocessing.py`): 48/48 passed.
  - Existing A14/A15/foundation traffic tests (`test_foundation.py`, `test_a14_road_network.py`, `test_a15_connectivity_adjacency.py`): 19/19 passed.

---

## 19–20. Cleanup Performed & Storage Reclaimed
- Removed 9 `__pycache__` directories (30 `.pyc` files), `.pytest_cache`, `frontend/.next` (Next.js build cache), `frontend/tsconfig.tsbuildinfo`, and 2 leftover synthetic test artifacts in `datasets/reports/a6_temporal_audits/` (`gap_network_temporal_continuity.json`, `test_network_temporal_continuity.json`).
- **Repository Size Before Cleanup:** 6,094,347,279 bytes
- **Repository Size After Cleanup:** 5,929,793,591 bytes
- **Total Space Reclaimed:** **164,553,688 bytes (156.93 MiB / 164.55 MB)**

---

## 21–22. Known Limitations & Remaining Work
- **Known Limitations:** Sensor coordinate metadata (`graph_sensor_locations.csv` / PEMS-BAY sensor metadata) is absent from `datasets/raw/`, leaving `road_id` and `graph_edge_id` null until coordinates are provided.
- **Remaining Work:**
  1. **A16 — Graph Data Validation and Quality Reporting** (`backend/app/ml/traffic/validate_graph.py`, `quality_report.py`).
  2. Supplying sensor lat/lon metadata to populate `road_id` and `graph_edge_id` via `sensor_mapping.py`.

---

## Final Status
- **Dataset audit:** COMPLETE
- **Feature engineering audit:** COMPLETE
- **Harmonized dataset:** COMPLETE
- **Sensor metadata inventory:** COMPLETE
- **Repository cleanup:** COMPLETE
- **Testing:** VERIFIED
