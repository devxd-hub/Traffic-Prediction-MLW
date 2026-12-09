# ROADGUARD — Phase 1 Complete Integration & Data Lineage Audit

**Audit Date:** 2026-12-09  
**Audit Scope:** Full-stack inspection of Next.js frontend (`frontend/`), FastAPI backend (`backend/app/`), database/migrations (`data/roadguard_local.db`, `backend/alembic/`), supplied datasets (`datasets/`), Group A ML models (`models/`), Group B RAG/Qdrant (`data/knowledge/`), LLM orchestration, and tests.

---

## 1. Supplied Dataset Inventory (Section 1.1)

| Dataset | Location | Format | Rows | Timestamp Fields | Geographic Fields | Road / Sensor IDs | Missing Values | Processed? | Used by Model | Imported into DB? (Before Repair) |
|---|---|---|---|---|---|---|---|---|---|---|
| `METR-LA.csv` | `datasets/raw/METR-LA.csv` | CSV (wide) | `34,272` timesteps x `207` sensors (`69.46 MB`) | Index column (`2012-03-01 00:00:00` .. `2012-06-27 23:55:00`, 5-min UTC naive) | None (`0/207` geocoded) | Numeric sensor IDs (`773869`, `767541`, ...), `road_id=None` | `0` NaN (`~8.1%` outage zeros preserved as missing) | Yes (`traffic_harmonized.*`, `metr_la_{train,val,test}.npz`) | XGBoost `traffic/metr_la`, LSTM, IsoForest/LOF/AE `anomaly/metr_la` | **No** (`traffic_observations = 0`) |
| `PEMS-BAY.csv` | `datasets/raw/PEMS-BAY.csv` | CSV (wide) | `52,116` timesteps x `325` sensors (`81.80 MB`) | Index column (`2017-01-01 00:00:00` .. `2017-06-30 23:55:00`, 5-min UTC naive) | None (`0/325` geocoded) | Numeric sensor IDs (`400001`, `400017`, ...), `road_id=None` | `0` NaN | Yes (`traffic_harmonized.*`, `pems_bay_{train,val,test}.npz`) | XGBoost `traffic/pems_bay`, LSTM, IsoForest/LOF/AE `anomaly/pems_bay` | **No** (`traffic_observations = 0`) |
| `metr_la_{train,val,test}.npz` | `datasets/processed/traffic_forecasting/splits/` | NPZ | `23,990` / `3,427` / `6,855` steps x `207` x `12` | `timestamps` array (`6,855` test steps) | None | `sensor_ids` (`207`) | Pre-cleaned float32 | Yes | Group A XGBoost & IsoForest inference splits | **No** (`traffic_observations = 0`, `anomaly_events = 0`) |
| `pems_bay_{train,val,test}.npz` | `datasets/processed/traffic_forecasting/splits/` | NPZ | `36,481` / `5,211` / `10,424` steps x `325` x `12` | `timestamps` array (`10,424` test steps) | None | `sensor_ids` (`325`) | Pre-cleaned float32 | Yes | Group A XGBoost & IsoForest inference splits | **No** (`traffic_observations = 0`, `anomaly_events = 0`) |
| `sensor_metadata_inventory.csv` | `datasets/processed/harmonized/sensor_metadata_inventory.csv` | CSV | `532` (`207` METR-LA + `325` PEMS-BAY) | None | `latitude`, `longitude` empty (`coordinates_unavailable_in_repository`) | `sensor_id`, `dataset_id`, `road_id=null` | `latitude`, `longitude`, `road_id`, `graph_edge_id` 100% null | Yes | Tool/API sensor lookup | **Not persisted** (`road_segments = 0`) |
| `traffic_harmonized.{parquet,csv}` | `datasets/processed/harmonized/` | Parquet / CSV | `24,032,004` | `timestamp` | `road_id` / `graph_edge_id` all null | `sensor_id`, `dataset_id` | `road_id` 24,032,004 nulls | Yes | Group A training/splits | Summarized/window-ingested (full 24M rows stay in Parquet) |
| `dataset_traffic_accident_prediction1.csv` | `datasets/raw/dataset_traffic_accident_prediction1.csv` | CSV | `840` (`784` clean + `56` quarantined) | Coarse `Time_of_Day` | None | `original_row_index` / `record_id` only | Raw has `~42` missing targets (`Accident`); processed `0` nulls | Yes (`accident_risk_prepared.{csv,parquet}`, `splits/{train,val,test}.parquet`) | LogReg, Random Forest, XGBoost (`models/accident_risk/`) | **No** (`predictions = 0`) |
| `indian_city_annual_risk_profile.csv` + `road-accidents-2024-cities-*.csv` | `datasets/processed/accident_risk/`, `datasets/raw/`, `datasets/processed/` | CSV / Parquet | `50` cities | `report_year` (`2023`, `2024`) | `latitude`, `longitude`, `is_valid_coordinates=1` (city centroids) | City name (`City`), `road_id=None` | `0` in prepared profile | Yes | Historical accident tools & city context | **No** (`accident_records = 0`) |
| `road-accidents-2024-states-*_geospatial.csv` + national summary CSVs | `datasets/raw/`, `datasets/processed/` | CSV | `37` states/UTs + `9` national summary CSVs | Year (`2014–2024`) | State centroid `latitude`, `longitude` (`36` valid + 1 India total row) | State name (`State`), `road_id=None` | National total row has `is_valid_coordinates=0` | Yes | State-level historical accident lookup | **No** (`accident_records = 0`) |
| Knowledge Corpus (7 PDFs + 30 `docs/ml/*.md`) | `data/knowledge/raw/`, `docs/ml/`, `data/knowledge/qdrant_db/` | PDF / MD / JSON / Qdrant | `37` docs / `1,849` chunks (`384`-d BGE-small-en-v1.5) | `publication_date` | N/A | `doc_id`, `chunk_id`, `page`, `section` | Verified in `documents_metadata.json` | Yes (Qdrant + BM25 indexed) | Group B Hybrid RAG & Citation Manager | **Partial** (`Qdrant` populated; relational `knowledge_documents = 0`) |

---

## 2. End-to-End Data Lineage Trace (Before Repair)

1. **Overview Cards & Traffic Chart (`/` -> `GET /api/v1/health`, `GET /api/v1/traffic/history`, `POST /api/v1/traffic/forecast`, `GET /api/v1/anomalies/events`):**
   - Frontend [`frontend/src/lib/api.ts`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/lib/api.ts) appends endpoint paths (`/health`, `/traffic/history`, etc.) onto `NEXT_PUBLIC_API_BASE_URL` (default `http://127.0.0.1:8000/api/v1`).
   - **Failure 1 (Base URL / Prefix 404):** `resolveApiBaseUrl()` returned user-supplied `http://127.0.0.1:8000` verbatim without `/api/v1`, causing EVERY endpoint helper (`/traffic/history`, `/traffic/forecast`, `/anomalies/events`, `/risk/predict`, `/health`) to request root paths (`GET /traffic/history`, `POST /traffic/forecast`, etc.) -> **HTTP 404**! Meanwhile `page.tsx` also hid the `fetchHealth` error detail and displayed static text `Health endpoint unreachable`.
   - **Failure 2 (Unconfigured Default SQLite Path):** `backend/app/core/config.py` defaulted `database_url` to `sqlite:///./roadguard_backend.db` (file absent on disk, resolved against CWD instead of `PROJECT_ROOT`), while `data/roadguard_local.db` existed on disk **but had `0` rows in all 16 tables** (`traffic_observations=0`, `accident_records=0`, `anomaly_events=0`, `predictions=0`, `explanations=0`, `knowledge_documents=0`, `model_versions=0`).
   - **Failure 3 (Health Check Blind Spot):** `backend/app/services/system_health.py::inspect_system_readiness()` only checked `components[:2]` (`ml_artifacts` and `vector_db`) when computing `overall_status = "DEGRADED"`, ignoring `database` (`components[3]`) unavailability and lacking schema/data readiness probes.
   - **Failure 4 (Hardcoded Null Risk on Overview):** [`frontend/src/app/page.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/page.tsx) passed `<RiskPanel prediction={null} />` unconditionally instead of surfacing persisted or dataset-derived Group A risk predictions.
2. **Traffic & Map (`/traffic` -> `/traffic/forecast`, `/traffic/history`, `/risk/hotspots`):**
   - Route labels omitted `/api/v1`.
   - Only 1 hardcoded default sensor per dataset (`773869` / `400001`) instead of querying the `532` verified sensors in `sensor_metadata_inventory.csv`.
   - Default India map query (`28.5..28.6`, `77.08..77.18`) returned `0` recorded accidents because `accident_records` had `0` rows in DB AND `ingest_morth_city_risk_csv` stripped real MoRTH city `latitude`/`longitude` (`latitude=None, longitude=None` even when `is_valid_coordinates == 1`).
   - Notice: `METR-LA`/`PEMS-BAY` genuinely have **`0/532` geocoded coordinates** — `road_id = null` is honest domain truth and MUST NOT be fabricated.
3. **Risk & Anomalies (`/risk` -> `/risk/predict`, `/risk/explain`, `/anomalies/detect`, `/anomalies/events`):**
   - `simulateOutageZeros` on `/risk` injected hardcoded synthetic `{ timestamp: '2026-12-09T05:00:00Z', traffic_speed: 0 }` instead of real dataset outage observations (actual `METR-LA.csv` has real `0.0` outage readings, e.g., sensor `773869` at `2012-03-01T00:15:00Z`).
   - Anomaly table did not auto-load stored events on mount (`events=[]`), and `accident_risk_prepared.csv` real test rows (`784` verified dataset rows) were not accessible from UI.
4. **AI & Knowledge (`/assistant` -> `/ai/chat`, `/knowledge/search`):**
   - **Category Filter Mismatch Defect:** `assistant/page.tsx` and `backend/app/schemas/ai.py` used `'mv_act' | 'nhai' | 'who' | 'research' | 'ml_docs'`, whereas Qdrant payloads & `tools/registry.py` store `'laws_and_regulations' | 'government_reports' | 'road_safety_guidelines' | 'research_papers' | 'technical_documentation'` -> filtering by any category returned **`0` hits**!
   - Backend LLM config `backend/app/llm/provider/config.py` called `load_dotenv(override=False)` without explicit `PROJECT_ROOT / ".env"` path.
5. **Scenarios & Reports (`/scenarios` -> `/scenarios/simulate`, `/reports/generate`):**
   - **Synthetic Data Policy Violation:** `frontend/src/app/scenarios/page.tsx` lines 69–72 contained a hardcoded synthetic array `traffic_speed: 62.0 - idx * 0.4` for `traffic_forecasting` baseline scenarios instead of fetching real sensor observations from the backend/dataset.
6. **Frontend Dev/Build Runtime & CORS (`frontend/next.config.ts`, `backend/app/core/config.py`):**
   - `cors_origins` only whitelisted port `3000`, breaking local dev if Next.js opens on `3001` or `127.0.0.1:3001`.
   - `frontend/next.config.ts` specifies `@tailwindcss/turbopack`, which panics on Windows `next build` unless `--webpack` is passed; dev behavior also requires verification.

---

## 3. Prioritized Repair Plan

1. **Phase 2 & 3 (Connectivity, Health, CORS, API Normalization):**
   - Fix `backend/app/core/config.py` (resolve SQLite URLs relative to `PROJECT_ROOT`, default local DB to `data/roadguard_local.db`, expand dev CORS for `:3000` & `:3001`).
   - Fix `backend/app/services/system_health.py` & `backend/app/schemas/system.py` so `GET /api/v1/health` honestly checks `backend_app`, `database` (connected + schema/migrations + ingested row counts), `postgis`, `knowledge_vector_db` (`qdrant`), `group_a_ml_artifacts`, `rag_pipeline`, and `llm_provider`, marking `overall_status = "DEGRADED"` whenever any critical local component (`database`, `ml`, `vector_db`, `rag`) is unavailable.
   - Fix `frontend/src/lib/api.ts::resolveApiBaseUrl()` to automatically normalize host-only URLs (`http://127.0.0.1:8000` -> `http://127.0.0.1:8000/api/v1`) while preserving custom paths, preventing `404` on `/traffic/history` etc.
   - Fix `KnowledgeSearchRequest` + `assistant/page.tsx` category filter mismatch so Qdrant category filtering actually matches stored chunk categories.
2. **Phase 4 (Real Data Ingestion & Provenance):**
   - Preserve `road_id=None` for all `532` unmapped traffic sensors (`0/532` geocoded).
   - Preserve verified MoRTH city/state coordinates (`is_valid_coordinates=1`, `road_id=None`) when ingesting `indian_city_annual_risk_profile.csv` & `road-accidents-2024-states-road-accidents_geospatial.csv`.
   - Build & execute idempotent `backend/app/services/ingestion.py` + `scripts/ingest_supplied_data.py` populating `data/roadguard_local.db` from genuine `metr_la_test.npz`, `pems_bay_test.npz`, MoRTH CSVs, real `AnomalyEvent` + SHAP `Explanation` detections, real `XGBoost` & `LogisticRegression` predictions evaluated on real dataset rows, `model_versions`, and `knowledge_documents` (`37` corpus docs).
   - Add read-only dataset exposure endpoints (`/api/v1/traffic/sensors`, `/api/v1/traffic/sample-window`, `/api/v1/risk/samples`, `/api/v1/risk/predictions`) backed exclusively by supplied repository data & DB records.
3. **Phase 7–9 (Frontend Pages Cleanup, E2E Verification, Final Docs & `DONE-WORK.md`):**
   - Remove all synthetic baseline arrays from `scenarios/page.tsx` & `risk/page.tsx`, wire `/` (`Overview`), `/traffic`, `/risk`, `/assistant`, `/scenarios` to real endpoints with explicit loading/empty/error handling, execute full automated & live tests, and publish all required reports.
