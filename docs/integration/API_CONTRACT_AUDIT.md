# ROADGUARD — Phase 3 API Contract Audit (`Frontend <-> FastAPI /api/v1`)

**API Base Prefix:** `/api/v1` (registered in [`backend/app/main.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/main.py) & [`backend/app/api/v1/router.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/api/v1/router.py))  
**Envelope Contract:** Success -> `APIResponse[T]`; Errors -> `ErrorResponse` (`code`, `message`, `status_code`, `details`, `meta`).

---

## 1. Existing FastAPI `/api/v1` Routes vs. Frontend Helpers

| Method | Backend Full Path | Auth / Dependency | Backend Request / Query Schema | Backend Response `data` Schema | Frontend Helper ([`api.ts`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/lib/api.ts)) | Contract Audit Findings |
|---|---|---|---|---|---|---|
| `GET` | `/api/v1/health` | Open | — | `HealthCheckData` | `fetchHealth()` (`/health`) | **Bugs found:** (1) `resolveApiBaseUrl()` failed with 404 when `NEXT_PUBLIC_API_BASE_URL` omitted `/api/v1`; (2) `system_health.py` ignored `database` status in `overall_status`, lacked separate PostGIS & RAG checks; (3) `types/roadguard.ts` omitted `details` & `blocked_upstream_capabilities`; (4) `page.tsx` hid HTTP reason. |
| `GET` | `/api/v1/system/info` | Open | — | `SystemInfoData` | `fetchSystemInfo()` (`/system/info`) | Aligned (update `available_endpoints` list for any new read-only endpoints). |
| `GET` | `/api/v1/system/metrics` | Open | — | `SystemMetricsData` | Optional telemetry inspect | Aligned (`X-Process-Time-Ms` emitted on all responses). |
| `POST` | `/api/v1/system/validate` | Open | `FoundationValidationRequest` | `FoundationValidationResponse` | — | Aligned. |
| `POST` | `/api/v1/auth/register` | Open (gated by `allow_self_registration`) | `UserRegisterRequest` | `UserPublic` (`201`) | `registerUser()` | Aligned. |
| `POST` | `/api/v1/auth/login` | Open | `UserLoginRequest` | `TokenData` | `loginUser()` | Aligned. |
| `GET` | `/api/v1/auth/me` | `Bearer JWT` | — | `UserPublic` | `fetchCurrentUser()` | Aligned. |
| `POST` | `/api/v1/auth/logout` | `Bearer JWT` | — | `LogoutData` | `logoutUser()` | Aligned. |
| `GET/POST/PATCH` | `/api/v1/admin/*` | `Bearer JWT` (`role=admin`) | Admin user/role/status schemas | `Admin*Data` | Admin CLI / API clients | Aligned (server-side RBAC). |
| `POST` | `/api/v1/traffic/forecast` | `require_api_key` | `TrafficForecastRequest` | `TrafficForecastData` | `postTrafficForecast()` (`/traffic/forecast`) | Returns `404` if base URL lacks `/api/v1`; JSX label omitted `/api/v1`; blocked Graph WaveNet returns `503`. |
| `GET` | `/api/v1/traffic/history` | `require_api_key` | `TrafficHistoryQuery` (`dataset_id`, `sensor_id`, `road_id`, `start_utc`, `end_utc`, `limit`) | `TrafficHistoryData` | `fetchTrafficHistory()` (`/traffic/history`) | Returns `404` if base URL lacks `/api/v1`; returned `count: 0` before Phase 4 DB ingestion; needs time-range controls & sensor discovery in UI. |
| `POST` | `/api/v1/risk/predict` | `require_api_key` | `AccidentRiskFeatureInput` | `RiskPredictionData` | `postRiskPredict()` (`/risk/predict`) | Returns `404` if base URL lacks `/api/v1`; Overview page passed `prediction={null}` instead of loading real DB/dataset risk prediction. |
| `GET` | `/api/v1/risk/hotspots` | `require_api_key` | `RiskHotspotsQuery` (`bbox` or `radius`) | `RiskHotspotsData` | `fetchRiskHotspots()` (`/risk/hotspots`) | `accident_records` table was empty (`0` rows) and MoRTH city CSV ingestion discarded valid city coordinates (`latitude=None, longitude=None`). |
| `POST` | `/api/v1/risk/explain` | `require_api_key` | `AccidentRiskFeatureInput` | `RiskExplanationData` | `postRiskExplain()` (`/risk/explain`) | Aligned (`is_causal=False` strictly enforced). |
| `POST` | `/api/v1/anomalies/detect` | `require_api_key` | `AnomalyDetectRequest` | `AnomalyDetectData` | `postAnomalyDetect()` (`/anomalies/detect`) | `risk/page.tsx` outage test used hardcoded synthetic `2026-12-09` timestamps instead of real `METR-LA` outage window or clean split selector. |
| `GET` | `/api/v1/anomalies/events` | `require_api_key` | `AnomalyEventsQuery` | `AnomalyEventsListData` | `fetchAnomalyEvents()` (`/anomalies/events`) | Returned `404` if base URL lacks `/api/v1`; `anomaly_events` table had `0` rows before Phase 4 ingestion; `/risk` page didn't load events on mount. |
| `POST` | `/api/v1/knowledge/search` | `require_api_key` | `KnowledgeSearchRequest` | `KnowledgeSearchData` | `postKnowledgeSearch()` (`/knowledge/search`) | **Critical schema bug:** `KnowledgeSearchRequest.category` & `assistant/page.tsx` used `'mv_act' | 'nhai' | 'who' | 'research' | 'ml_docs'` while Qdrant metadata stores `'laws_and_regulations' | 'government_reports' | 'road_safety_guidelines' | 'research_papers' | 'technical_documentation'`. |
| `POST` | `/api/v1/ai/chat` | `require_api_key` | `AIChatRequest` | `AIChatData` | `postAiChat()` (`/ai/chat`) | Aligned; `LLMProviderConfig.from_env()` only read CWD `.env` rather than `PROJECT_ROOT / ".env"`. |
| `POST` | `/api/v1/scenarios/simulate` | `require_api_key` | `ScenarioSimulateRequest` | `ScenarioSimulateData` | `postScenarioSimulate()` (`/scenarios/simulate`) | `scenarios/page.tsx` fed synthetic `62.0 - idx * 0.4` array for `traffic_forecasting` domain instead of real stored/dataset observations. |
| `POST` | `/api/v1/reports/generate` | `require_api_key` | `ReportGenerateRequest` | `ReportGenerateData` | `postReportGenerate()` (`/reports/generate`) | `scenarios/page.tsx` risk/scenario report option used hardcoded inline `BASELINE_RISK_12`; should support real dataset/scenario rows. |

---

## 2. Read-Only Data Discovery Endpoints Needed (Real Supplied Data Only)

To eliminate hardcoded frontend arrays and expose genuine repository assets cleanly without fabricating data:
1. `GET /api/v1/traffic/sensors` — Lists verified `METR-LA` (`207`) and `PEMS-BAY` (`325`) sensor inventory rows from `datasets/processed/harmonized/sensor_metadata_inventory.csv` (`road_id=None`, real telemetry summary stats, zero fabricated GPS).
2. `GET /api/v1/traffic/window` — Returns a genuine contiguous 12-step 5-minute speed window (`TrafficObservationStep[]`) directly from `metr_la_test.npz` / `pems_bay_test.npz` for real `traffic_forecasting` scenarios or inspection (no synthetic speed arrays in frontend).
3. `GET /api/v1/risk/samples` — Returns genuine pre-cleaned non-leaking rows from `datasets/processed/accident_risk/accident_risk_prepared.csv` (with original `record_id`, `split`, and 12 raw input features) plus latest persisted `accident_risk` prediction from DB (`predictions` table) for `/risk`, `/scenarios`, and Overview.
