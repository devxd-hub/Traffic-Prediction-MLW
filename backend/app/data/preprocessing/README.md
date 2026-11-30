# ROADGUARD – A.2 Data Processing & Validation Documentation

## 1. Overview & Architecture

The ROADGUARD Preprocessing & Validation package (`backend.app.data.preprocessing`) implements modules corresponding to ROADGUARD Master Taskbook items:

- **A4 – Data Cleaning** (`backend/app/data/preprocessing/cleaning.py`)
- **A5 – Data Normalization and Transformation** (`backend/app/data/preprocessing/normalization.py`)
- **A6 – Temporal Data Processing** (`backend/app/data/preprocessing/temporal.py`)
- **A7 – Geospatial Data Processing** (`backend/app/data/preprocessing/geospatial.py`)
- **A8 – Data Validation Pipeline** (`backend/app/data/preprocessing/validation.py`)
- **Audit & Lineage Tracking** (`backend/app/data/preprocessing/lineage.py`)
- **Reporting & Audits** (`backend/app/data/preprocessing/reporting.py`)
- **Orchestration Pipeline** (`backend/app/data/preprocessing/pipeline.py`)
- **Schemas & Configuration** (`backend/app/data/preprocessing/config.py`)

## 2. Processed Datasets

All raw datasets in `datasets/raw/` remain untouched and preserved (raw data immutability).

### 2.1 Tabular Accident Prediction (`dataset_traffic_accident_prediction1.csv`)
- **Raw observations**: 840 rows, 14 columns.
- **Cleaning & Isolation**:
  - 42 rows with missing target `Accident` isolated and quarantined to `datasets/processed/dataset_traffic_accident_prediction1_quarantined.csv`.
  - 798 clean records processed with deterministic lineage tracking (`record_id`).
  - Feature missing values flagged with `<feature>_was_missing` and imputed deterministically (median for numeric, 'Unknown' for categorical).
- **Transformation & Normalization**:
  - Continuous variables (`Speed_Limit`, `Driver_Age`, `Driver_Experience`, `Traffic_Density`, `Number_of_Vehicles`) standardized with `StandardScaler` (parameters tracked to prevent leakage).
  - Categoricals (`Weather`, `Road_Type`, `Time_of_Day`, `Accident_Severity`, `Road_Condition`, `Vehicle_Type`, `Road_Light_Condition`) one-hot encoded deterministically.
- **Output**: `datasets/processed/dataset_traffic_accident_prediction1_cleaned.csv`.

### 2.2 Sensor Traffic Networks (`METR-LA.csv` and `PEMS-BAY.csv`)
- Sensor time-series matrices with 5-minute sampling frequencies.
- Renamed unnamed index to `timestamp`.
- Verified temporal monotonicity and continuity (`verify_temporal_continuity`).
- Generated cyclical temporal features (`hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `month_sin`, `month_cos`) and date parts (`hour`, `dayofweek`, `month`, `is_weekend`).
- Outages (0.0 speeds) distinguished from sensor dropouts without synthetic generation.
- **Outputs**:
  - `datasets/processed/METR-LA_processed.csv`
  - `datasets/processed/PEMS-BAY_processed.csv`
  - Temporal audit reports in `datasets/reports/`.

### 2.3 Indian Road Accidents Statistics 2014–2024
- Cleared formatting quirks (e.g. Indian comma groupings `"3,28,727"`, percentage strings `"-5.6%"`).
- Separated observation rows from summary/total/percentage rows (`separate_summary_rows`).
- Enriched city records with canonical WGS84 coordinates (`latitude`, `longitude`) validated against India's bounding box (6.0°N–38.5°N, 68.0°E–98.5°E).
- **Outputs**:
  - `datasets/processed/road-accidents-2024-cities-accidents-fatalities_cleaned.csv`
  - `datasets/processed/road-accidents-2024-cities-accidents-fatalities_summaries.csv`
  - And corresponding cleaned observation/summary files for each statistical table.

## 3. Running Preprocessing and Tests

### Run Pipeline
```bash
python -c "from backend.app.data.preprocessing.pipeline import RoadguardDataPipeline; RoadguardDataPipeline().run_all()"
```

### Run Unit Tests
```bash
python -m unittest discover -s backend/tests/preprocessing -v
```
