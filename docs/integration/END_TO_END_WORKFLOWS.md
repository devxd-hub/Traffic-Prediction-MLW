# ROADGUARD — End-to-End Integration Workflows & Verification Matrix (`C44`)

## 1. Tested Full-Stack Workflows (`backend/tests/integration/test_c40_c44_system_integration.py` & `frontend/tests/api-client-and-integration.test.ts`)

| # | Workflow | Connected Path (`UI -> API -> Service -> ML/RAG/LLM -> DB`) | Verification Status |
|---|---|---|---|
| **1** | **Traffic Forecast** | `/traffic` -> `POST /api/v1/traffic/forecast` (`JWT`) -> `execute_validated_tool("get_traffic_forecast")` -> `TrafficForecastEngine` (`XGBoost`, `metr_la`, `15m`) -> `save_traffic_forecast_prediction` (`predictions`, `model_versions`) -> UI chart & forecast card | **VERIFIED END-TO-END** (Real ML + Real DB + Live Frontend Client) |
| **2** | **Accident Risk** | `/risk` -> `POST /api/v1/risk/predict` (`JWT`) -> `execute_validated_tool("get_accident_risk")` -> `AccidentRiskEngine` (`logistic_regression`, `NOT_CALIBRATED`) -> `save_accident_risk_prediction` (`is_hypothetical=True`) -> `RiskPanel` | **VERIFIED END-TO-END** (Real ML + Real DB + Live Frontend Client) |
| **3** | **Risk Explanation** | `/risk` -> `POST /api/v1/risk/explain` (`JWT`) -> `RoadguardExplainer.explain_risk_local` + `standardize_explanation` -> `save_accident_risk_prediction` + lossless `save_explanation` (`is_causal=False`) -> `ShapExplanationPanel` | **VERIFIED END-TO-END** (Real SHAP + Lossless DB Link + Live Frontend Client) |
| **4** | **Historical Traffic** | `/`, `/traffic` -> `GET /api/v1/traffic/history` (`JWT`) -> `query_traffic_observations` -> UTC `+00:00` normalized `TrafficHistoryRecord[]` -> `TrafficChart` | **VERIFIED END-TO-END** (Real DB Query + UTC Contract + Live Frontend Client) |
| **5** | **Knowledge Search** | `/assistant` -> `POST /api/v1/knowledge/search` (`JWT`) -> `retrieve_guidelines_with_chunks` -> Qdrant ONNX + BM25 Hybrid RRF -> `select_context_chunks` + `generate_citations` + `validate_citations` -> Citation cards | **VERIFIED END-TO-END** (Real Qdrant/BM25 + Real Citations + Live Frontend Client) |
| **6** | **AI Safety Question w/ Citations** | `/assistant` -> `POST /api/v1/ai/chat` (`JWT`) -> `IntentClassifier` -> `search_safety_guidelines` RAG tool -> `build_aggregated_context` -> LLM (`_DeterministicIntegrationLLM` stub / live `503` guard) -> `validate_llm_response` + `validate_citations` -> `record_ai_turn_audit` (`ai_conversations`, `ai_messages`, `tool_logs`) | **VERIFIED WITH DETERMINISTIC STUB LLM** + Real RAG/Tools/DB Audit (`503` live guard verified without `GEMINI_API_KEY`) |
| **7** | **Scenario Comparison** | `/scenarios` -> `POST /api/v1/scenarios/simulate` (`JWT`) -> `ScenarioDefinition` -> `apply_scenario_modifications` -> `run_scenario_simulation` (real baseline & scenario Group A inference + SHAP + RAG) -> `ScenarioSimulateData` (`is_hypothetical=True`) -> Comparison cards & diffs | **VERIFIED END-TO-END** (Real Group A ML/SHAP + Live Frontend Client) |
| **8** | **Report Generation** | `/scenarios` -> `POST /api/v1/reports/generate` (`JWT`) -> live Scenario/Forecast execution -> `generate_*_report` -> `validate_generated_report` (`strict_validation=True`) -> JSON & Markdown download | **VERIFIED END-TO-END** (Real Report Generator/Validator + Live Frontend Client) |

---

## 2. Classification Summary (Honest Status)

- **Tested Against Real Services & Verified End-to-End:** Workflows **1, 2, 3, 4, 5, 7, 8**, Authentication (`C26–C27`), ML missing/blocked artifact handling (`C40`), Explainability lossless DB linkage (`C41`), RAG citation provenance (`C42`), and Tool/AI DB audit logging (`C43`).
- **Tested With Deterministic Stub + Live Failure Guard:** Live external Gemini text generation inside Workflow **6** (`GEMINI_API_KEY` not provisioned in test environment; live endpoint verified returning `503 SERVICE_UNAVAILABLE` cleanly while deterministic stub exercises full orchestration + DB persistence).
- **Blocked / External Infrastructure Pending:** Spatial Graph WaveNet/DCRNN/STGCN forecasting (`0/532` geocoded traffic sensors), external operational weather feed (`UNAVAILABLE`), and live PostgreSQL + PostGIS host instance (`C5–C6`).
