# ROADGUARD — System Integration Architecture (`C40–C44`)

## 1. Unified Multi-Layer Architecture

ROADGUARD integrates **Group A (Data, ML, Anomaly, Explainability)**, **Group B (RAG, LLM Orchestration, Scenario Engine, Report Generator)**, and **Group C (PostgreSQL/PostGIS, FastAPI `/api/v1`, Security/RBAC, Next.js App Router)** through explicit typed contracts rather than cross-layer shortcuts:

```text
Next.js Frontend (C30–C39: /, /traffic, /risk, /assistant, /scenarios)
   │  Typed REST + Bearer JWT (`frontend/src/lib/api.ts`)
   ▼
FastAPI Gateway (`/api/v1`, C1–C4, C16–C29)
   ├── Security Middleware: Size Limit (413), Sliding Rate Limit (429), CORS, Headers
   ├── Unified Auth/RBAC (`deps.py`): PyJWT HS256 + `revoked_tokens` + `scrypt` Users
   ├── Group C Services (`backend/app/services/`):
   │     ├── `traffic`, `weather`, `accidents`, `predictions`, `anomalies`, `explanations`
   │     ├── `geo` (`SRID 4326` Haversine + BBox + Ambiguity-safe Road Matching)
   │     └── `ai_audit` (`AIConversation`, `AIMessage`, `ToolLog` persistence)
   ├── Group A Inference & Explainability (`backend/app/ml/`, `backend/app/explainability/`):
   │     ├── `TrafficForecastEngine` (XGBoost multi-horizon artifacts under `models/traffic/`)
   │     ├── `AccidentRiskEngine` (`logistic_regression`, `random_forest`, `xgboost` under `models/accident_risk/`)
   │     ├── `AnomalyEventService` (`IsolationForest` under `models/anomaly/`)
   │     └── `RoadguardExplainer` + `standardize_explanation` (`TreeSHAP` / `LinearSHAP`)
   └── Group B AI & Knowledge (`backend/app/rag/`, `backend/app/llm/`, `backend/app/intelligence/`):
         ├── Hybrid RAG (`Qdrant` + `BM25` RRF -> `select_context_chunks` -> `Citation` + Tier 1/2 Validator)
         ├── `ROADGUARD_TOOLS` allowlist + Pydantic schemas (`execute_validated_tool`)
         ├── `RoadguardOrchestrator` (Intent Classifier -> Context Aggregator -> LLM -> Validator -> Session Memory)
         └── `scenario_engine` (`ScenarioDefinition` -> `run_scenario_simulation`) & `report_generator`
```

---

## 2. Module Connection Verification (`C40–C43`)

### C40 — ML Integration
- Backend routes (`POST /api/v1/traffic/forecast`, `/risk/predict`, `/anomalies/detect`) call strictly read-only inference modules (`TrafficForecastEngine`, `_build_risk_engine`, `AnomalyEventService`) — never training scripts (`training/traffic/`, `training/ml_runner.py` CLI routines are not invoked as training jobs).
- Feature ordering (`feature_list.json`), train-only scaler params (`preprocessing_metadata.json`), categorical enums (`ACCIDENT_PREDICTION_SCHEMA`), and missing/blocked artifact paths (`ArtifactNotFoundError`, `graph_wavenet` `503`) fail fast without silent fallback.

### C41 — Explainability Integration
- `RoadguardExplainer` loads exact frozen model artifacts and training backgrounds, pairs every local SHAP vector to `prediction_id` or `event_id`, standardizes output via `standardize_explanation`, and persists losslessly via `save_explanation` (`is_causal = false`, preserving `target_variable`, `contribution_direction_semantics`, `timestamp`, `prediction_output_reference`, and `important_features`).

### C42 — RAG Integration
- Document metadata (`doc_id`, `chunk_id`, `chunk_key`, `title`, `source`, `category`, `page`, `section`, `document_identifier`) survives ingestion -> PyMuPDF/OCR extraction -> chunking -> ONNX embeddings -> Qdrant vector + BM25 payload -> Hybrid RRF retrieval (`retrieve_guidelines_with_chunks`) -> context selection -> citation generation -> two-tier `validate_citations` verification.
- Optional cross-encoder reranking (`CrossEncoderReranker`, `DEFAULT_RERANKER_ENABLED = False`) remains cleanly toggleable without breaking citation metadata contracts.

### C43 — LLM & Tool Integration
- AI tool calls pass strictly through `ROADGUARD_TOOLS` allowlist + Pydantic `extra="forbid"` schemas (`execute_validated_tool`); unapproved tools return `ERROR`.
- `RoadguardOrchestrator` aggregates evidence into separated epistemic compartments (`[A]` Observations, `[B]` ML Predictions, `[C]` Non-Causal SHAP, `[D–E]` Citations, `[G]` Unavailable/Missing, `[H]` Caveats), validates citations and outputs via `validate_llm_response`, translates `LLMProviderError` cleanly to `503 SERVICE_UNAVAILABLE`, and persists turns & tool statuses to `ai_conversations`, `ai_messages`, and `tool_logs` via `record_ai_turn_audit`.

---

## 3. Known Environmental & Integration Boundaries

1. **Live LLM Synthesis:** Requires `GEMINI_API_KEY` or `GOOGLE_API_KEY` (`503 SERVICE_UNAVAILABLE` surfaced honestly otherwise; deterministic stub LLM used in CI tests).
2. **Host Database / Spatial Extension:** Live PostgreSQL `ROADGUARD_DATABASE_URL` and PostGIS binaries remain unconfigured on this Windows host; integration tests run against Alembic-migrated (`0001 -> 0002 -> 0003`) isolated SQLite databases plus offline PostgreSQL/PostGIS DDL emission.
3. **Ungeocoded Traffic Sensors & Weather Feed:** `0/532` `METR-LA`/`PEMS-BAY` sensors have GPS coordinates (`road_id = null`; graph models blocked); operational weather remains `UNAVAILABLE`.
