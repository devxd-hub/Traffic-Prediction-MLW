# ROADGUARD — Phase 4 Data Ingestion & Database Verification Audit

**Target Database:** `sqlite:///E:/PROJECTS/ROADGUARD-1/data/roadguard_local.db` (default resolved cleanly via [`backend/app/core/config.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/core/config.py), with full PostgreSQL/PostGIS Alembic DDL & runtime pooling support).  
**Ingestion Engine:** [`backend/app/services/ingestion.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/services/ingestion.py) & [`scripts/ingest_supplied_data.py`](file:///e:/PROJECTS/ROADGUARD-1/scripts/ingest_supplied_data.py).

---

## 1. Root Cause of Empty Dashboard State (Before Repair)

1. `backend/app/core/config.py` defaulted `database_url` to `sqlite:///./roadguard_backend.db` (absent on disk, CWD-relative).
2. `data/roadguard_local.db` had Alembic schema `0001..0003` applied, **but contained `0` rows in all operational tables** (`traffic_observations`, `accident_records`, `anomaly_events`, `predictions`, `explanations`, `knowledge_documents`).
3. [`ingest_morth_city_risk_csv`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/services/accidents/service.py) previously nulled out verified city `latitude`/`longitude` coordinates even where `is_valid_coordinates == 1`.

---

## 2. Supplied Datasets Ingested & Verified Counts

All records in `data/roadguard_local.db` originate **exclusively** from genuine supplied repository files and real Group A/B modules:

| Table | Source Asset(s) | Ingested / Verified Counts | Geographic & Identifier Provenance | Idempotency Verified |
|---|---|---|---|---|
| `traffic_observations` | `datasets/processed/traffic_forecasting/splits/{metr_la,pems_bay}_test.npz` | **`25,536` rows** (`9,936` `metr_la` across `207` sensors `[2012-06-04T04:45..08:40Z]`; `15,600` `pems_bay` across `325` sensors `[2017-05-25T19:20..23:15Z]`) | `road_id = Null`, `latitude = Null`, `longitude = Null` (**`0/532` sensors geocoded** — never fabricated) | `0` duplicates on re-run (`25,536` skipped) |
| `accident_records` | `datasets/processed/accident_risk/indian_city_annual_risk_profile.csv` (`50` cities) + `datasets/processed/road-accidents-2024-states-{road-accidents,fatalities}_geospatial.csv` (`37` rows) | **`87` rows** (`50` cities + `36` states/UTs + `1` All-India aggregate) | `road_id = Null`; verified MoRTH city/state centroids stored with `coordinate_granularity` (`city_centroid` / `state_centroid` / `national_or_none`) where `is_valid_coordinates == 1` | `0` duplicates on re-run (`87` skipped) |
| `anomaly_events` | Real held-out test slices scored by Group A `AnomalyEventService` (`isolation_forest`) | **Ingested cleanly (`14` unique baseline detections across `NORMAL`, `SENSOR_OUTAGE_EXCLUDED`, `STATISTICAL_ANOMALY`)** | Preserves `sensor_id`, `road_id = Null`, `is_confirmed_incident = false`, `anomaly_score = Null` for zero-speed outages | Timestamp-guarded (`0` duplicates on re-run) |
| `predictions` | Real Group A `TrafficForecastEngine` (`xgboost`, `15m/30m/60m`) + `AccidentRiskEngine` (`logistic_regression`, `NOT_CALIBRATED`) evaluated on complete test rows of `accident_risk_prepared.csv` | **`6` traffic forecasts + `5` risk baseline evaluations** | Risk rows flagged `is_hypothetical = true`, `calibration_status = NOT_CALIBRATED`, `road_id = Null` | Forecast timestamp & `record_id` guarded (`0` duplicates) |
| `explanations` | Real `RoadguardExplainer` (`TreeSHAP` / `LinearExplainer`) linked to persisted `Prediction` & `AnomalyEvent` rows | Linked SHAP attributions (`is_causal = false`) | Preserves non-causal warning metadata & model provenance | `0` duplicates |
| `knowledge_documents` | `data/knowledge/metadata/documents_metadata.json` + `data/knowledge/chunks/chunks.json` | **`37` indexed documents** (`1,849` Qdrant/BM25 chunks) | Preserves `doc_id`, `sha256`, `category`, `source_authority`, `total_pages`, `chunk_count` | `0` duplicates (`37` skipped) |
| `weather_observations` | None available | **`0` rows (intentional)** | Live/historical weather telemetry remains `UNAVAILABLE`; synthetic Kaggle categories barred | Anti-synthetic check active |
| `road_segments` / `road_connections` | `A14–A16` OSMnx graphs not extracted | **`0` rows (intentional)** | Spatial graphs & road-segment snapping await verified OSMnx road geometry | Enforced via FK + `0/532` guard |

---

## 3. Reproducible CLI Command

```powershell
python -B scripts\ingest_supplied_data.py
```

Running `scripts/ingest_supplied_data.py`:
1. Applies Alembic `head` (`20261208_0001 -> 20261208_0002 -> 20261209_0003`) to the configured `ROADGUARD_DATABASE_URL`.
2. Executes `ingest_all_supplied_data(db)` transactionally inside `DatabaseManager.session_scope()`.
3. Prints exact JSON insert/skip provenance counts (`0` duplicates on repeat execution).
