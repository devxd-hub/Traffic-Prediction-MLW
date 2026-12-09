# ROADGUARD — End-to-End Test Report (`C57`)

## 1. End-to-End Test Execution Scope

Verified complete user journeys across **built Next.js SSR pages** (`/` `/traffic` `/risk` `/assistant` `/scenarios` served via `npx next start -H 127.0.0.1 -p 13123`), the **centralized TypeScript API client** ([`frontend/src/lib/api.ts`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/lib/api.ts)), **live FastAPI `/api/v1`** (`uvicorn backend.app.main:app --host 127.0.0.1 --port 18123`), **real Group A ML/SHAP/Anomaly inference**, **real Group B Qdrant/BM25 RAG/Scenario/Report pipelines**, and **Alembic-migrated SQLite persistence**:

- Command: `python -B run_fe_be_integration.py` (`BypassSandbox: true`) invoking `node --experimental-strip-types --test tests/api-client-and-integration.test.ts` + live SSR probes.
- Plus full-stack backend authenticated 8-workflow integration test (`backend/tests/integration/test_c40_c44_system_integration.py`).

---

## 2. User Journey Verification Matrix

| # | User Journey | Frontend Trigger -> Backend Path | Normal Case Result | Failure / Guardrail Result |
|---|---|---|---|---|
| **1** | **View traffic forecasts** | `/traffic` & `/api/v1/traffic/forecast` (`XGBoost`, `metr_la`, `15m`, `persist=true`) & `/traffic/history` | **PASSED** (`target_unit='mph'`, `persisted=True`, history `count >= 2` UTC `+00:00`) | Blocked `graph_wavenet` returns `503`; bad ID returns `422`; unknown sensor returns `404` |
| **2** | **View road-risk information** | `/risk` & `/traffic` (`POST /risk/predict`, `GET /risk/hotspots`) | **PASSED** (`NOT_CALIBRATED`, `is_hypothetical=True`, `SRID 4326` road vs historical crash split) | Missing/invalid category returns `422`; empty bbox returns honest `0/532` coverage note |
| **3** | **Examine model explanations** | `/risk` (`POST /risk/explain` -> `RoadguardExplainer` -> DB `explanations`) | **PASSED** (`is_causal=False`, ranked SHAP `top_drivers`, full `metadata_json` saved) | Orphan explanation rejected; causal claims barred |
| **4** | **Ask AI assistant a question** | `/assistant` (`POST /ai/chat` + `RoadguardOrchestrator` + `ai_conversations`/`tool_logs` DB audit) | **PASSED** (with deterministic stub in backend integration suite & live `POST /ai/chat` in Group B Gemini run `54/54`) | Without `GEMINI_API_KEY` or offline network, UI receives controlled `503 SERVICE_UNAVAILABLE` |
| **5** | **Retrieve knowledge with citations** | `/assistant` (`POST /knowledge/search` -> Qdrant + BM25 RRF -> `Citation`) | **PASSED** (live corpus hits + page/source citation objects + two-tier validation) | Whitespace query returns `422`; locked vector store returns `503` |
| **6** | **Run a hypothetical scenario** | `/scenarios` (`POST /scenarios/simulate` -> `ScenarioDefinition` -> baseline vs scenario) | **PASSED** (`is_hypothetical=True`, `feature_changes`, baseline/modified deltas & limitations) | Unsupported `increased_rainfall` on `traffic_forecasting` returns `422` |
| **7** | **Generate a report** | `/scenarios` (`POST /reports/generate` -> `generate_*_report` + `validate_generated_report`) | **PASSED** (`validation.valid=True`, JSON & Markdown exported, title/model/citations checked) | Missing required input fields returns `422` |

- **SSR Route Verification:** `/`, `/traffic`, `/risk`, `/assistant`, and `/scenarios` all returned `HTTP 200` on live `next start` (`19,707`–`21,976` bytes).
- **Node Frontend Test Suite:** **`4/4` tests passed (`0` failed, `0` skipped)**.
