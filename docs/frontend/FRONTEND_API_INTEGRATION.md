# ROADGUARD Frontend API Integration Guide (`C30–C39`)

## 1. Architecture Overview

The Next.js App Router frontend (`frontend/src/`) connects cleanly to the versioned ROADGUARD FastAPI backend (`/api/v1`) through one centralized client layer with zero duplicated fetch logic or hardcoded mock datasets:

- **Shared Types (`C31`):** [`frontend/src/types/roadguard.ts`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/types/roadguard.ts) — TypeScript interfaces aligned 1:1 with backend Pydantic v2 response/request contracts.
- **API Client (`C30`):** [`frontend/src/lib/api.ts`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/lib/api.ts) — single request wrapper handling base URL resolution, `AbortController` timeouts (`25s` standard, `60s` heavy ML/SHAP/LLM), Bearer JWT attachment, `APIResponse<T>` / `ErrorResponse` parsing, and network failure diagnostics (`ApiClientError`).
- **Async UI Hook:** [`frontend/src/lib/useAsyncAction.ts`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/lib/useAsyncAction.ts) — shared loading/error/code state formatter (`LoadingState`, `ErrorState`, `EmptyState` in [`StateBanner.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/components/StateBanner.tsx)).

---

## 2. Public Environment Configuration

Copy [`frontend/.env.example`](file:///e:/PROJECTS/ROADGUARD-1/frontend/.env.example) to `.env.local` if running against a non-default host/port:

```env
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000/api/v1
```

- **Secret Hygiene:** No API keys (`GEMINI_API_KEY`, `ROADGUARD_JWT_SECRET_KEY`, `ROADGUARD_API_ACCESS_KEY`) or database URLs are ever exposed in `NEXT_PUBLIC_*` variables.

---

## 3. Page-to-Endpoint Mapping (`C32–C39`)

| Route | Task IDs | Connected Backend Endpoints (`/api/v1`) | Key Components & Contracts |
|---|---|---|---|
| `/` | C32, C33, C35 | `GET /health`, `GET /traffic/history`, `POST /traffic/forecast`, `GET /anomalies/events` | [`page.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/page.tsx), [`TrafficChart.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/components/TrafficChart.tsx), [`RiskPanel.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/components/RiskPanel.tsx), [`AlertList.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/components/AlertList.tsx) |
| `/traffic` | C32, C34 | `POST /traffic/forecast`, `GET /traffic/history`, `GET /risk/hotspots` | [`traffic/page.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/traffic/page.tsx), [`Wgs84Map.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/components/Wgs84Map.tsx) (`SRID 4326` WGS84 bounding-box & radius spatial views) |
| `/risk` | C33, C35, C36 | `POST /risk/predict`, `POST /risk/explain`, `POST /anomalies/detect`, `GET /anomalies/events` | [`risk/page.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/risk/page.tsx), [`RiskPanel.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/components/RiskPanel.tsx), [`ShapExplanationPanel.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/components/ShapExplanationPanel.tsx), [`AlertList.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/components/AlertList.tsx) |
| `/assistant` | C22, C37 | `POST /ai/chat`, `POST /knowledge/search` | [`assistant/page.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/assistant/page.tsx) — `session_id` context, numbered citations, tool JSON inspector, corpus search |
| `/scenarios` | C38, C39 | `POST /scenarios/simulate`, `POST /reports/generate` | [`scenarios/page.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/scenarios/page.tsx) — hypothetical counterfactual comparison, traceability status, JSON & Markdown download |
| Global Topbar / Shell | C26, C30 | `GET /health`, `POST /auth/register`, `POST /auth/login`, `GET /auth/me`, `POST /auth/logout` | [`AppShell.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/components/AppShell.tsx), [`Topbar.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/Topbar.tsx), [`Sidebar.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/Sidebar.tsx) |

---

## 4. Scientific & Guardrail Fidelity in UI

- **No Fabricated Demo Charts:** Empty DB tables or missing road segments display explicit `EmptyState` guidance instead of placeholder arrays.
- **Map & Coordinate Consistency (`C34`):** All map inputs/markers use decimal **WGS84 (`SRID 4326`)** `(latitude, longitude)` and strictly separate predicted risk (`is_predicted_risk_only`, amber diamond) from recorded historical crash points (`is_confirmed_accident_location`, coral circle).
- **Risk & Anomaly Disclaimers (`C33`, `C35`, `C36`, `C38`):** Accident risk displays `NOT_CALIBRATED` and `Hypothetical Scenario`; anomalies explicitly display `Not a Confirmed Incident` (`is_confirmed_incident = false`) and `Excluded (Sensor Outage)` on `SENSOR_OUTAGE_EXCLUDED`; SHAP drivers display non-causal attribution disclaimers; scenario comparisons carry `HYPOTHETICAL SIMULATION ONLY`.

---

## 5. Known Limitations

1. **LLM Synthesis Credentials:** `/assistant` AI chat returns a structured `503 SERVICE_UNAVAILABLE` banner until `GEMINI_API_KEY` is configured on the backend; standalone `/knowledge/search` runs offline via Qdrant + BM25.
2. **Coordinate Coverage:** Because `0/532` `METR-LA`/`PEMS-BAY` traffic sensors carry GPS coordinates, `GET /api/v1/risk/hotspots` returns empty corridor matches unless geocoded `road_segments` are seeded in the backend database.
3. **Authentication Mode:** In development/test mode (`ROADGUARD_AUTH_REQUIRED=false`), operational endpoints are open without sign-in; in production (`ROADGUARD_AUTH_REQUIRED=true`), users sign in via the Topbar modal (`POST /api/v1/auth/login`).
