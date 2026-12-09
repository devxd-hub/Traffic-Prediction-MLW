# ROADGUARD — Phase 7 Frontend Integration Audit & Repairs

**Framework:** Next.js `16.4.6` (`App Router`, `React 19.3.0`, `Tailwind CSS 4`, `Recharts 3.11.3`)  
**API Client:** [`frontend/src/lib/api.ts`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/lib/api.ts) | **Types:** [`frontend/src/types/roadguard.ts`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/types/roadguard.ts)

---

## 1. Systemic Frontend Defects Found & Repaired

1. **Base URL Normalization Bug Causing 404s (`api.ts`):**
   - `resolveApiBaseUrl()` previously returned host-only `NEXT_PUBLIC_API_BASE_URL` values (e.g. `http://127.0.0.1:8000`) unchanged, causing browser calls to `/health`, `/traffic/history`, `/traffic/forecast`, `/anomalies/events`, and `/risk/predict` to fail with **HTTP 404**.
   - **Fix:** `resolveApiBaseUrl()` now automatically normalizes empty/root pathnames to `<origin>/api/v1` while preserving explicit path prefixes (`/api/v1`).
2. **Removed Synthetic & Static Fallback Data (`STRICT DATA POLICY`):**
   - [`scenarios/page.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/scenarios/page.tsx) previously generated synthetic `traffic_speed: 62.0 - idx * 0.4` arrays and inline risk dictionaries. Replaced with live `fetchTrafficWindow` (`GET /api/v1/traffic/window`) and `fetchRiskSamples` (`GET /api/v1/risk/samples`).
   - [`risk/page.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/risk/page.tsx) previously sent a hardcoded synthetic `simulateOutageZeros` (`2026-12-09T05:00:00Z`) array. Removed; anomaly scoring runs strictly on genuine dataset test split slices and persisted events load on mount.
   - [`page.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/page.tsx) previously passed `prediction={null}` unconditionally to `<RiskPanel />` and discarded `fetchHealth()` error details. Now loads real persisted risk predictions from `GET /api/v1/risk/samples` and surfaces explicit network/HTTP failure messages.
3. **Knowledge Base Category Filter Mismatch (`assistant/page.tsx`):**
   - Updated dropdown values to canonical Qdrant categories (`laws_and_regulations`, `government_reports`, `road_safety_guidelines`, `research_papers`, `technical_documentation`).
4. **Sensor Inventory, Time Filters & Geospatial Honesty (`traffic/page.tsx`, `Wgs84Map.tsx`):**
   - Loads verified `METR-LA` (`207`) and `PEMS-BAY` (`325`) sensor inventory (`GET /api/v1/traffic/sensors`), adds UTC time-window inputs (`start_utc`, `end_utc`), queries India WGS84 bbox (`GET /api/v1/risk/hotspots`) showing real MoRTH 2024 city/state crash centroids with explicit `road_id = Null` granularity labels, and preserves `0/532` unmapped sensor honesty.

---

## 2. Page-by-Page State Handling Verification

| Page | Routes / Components Covered | Loading State | Empty State | Error / Unavailable / Timeout | Synthetic / Mock Data In Production Flow |
|---|---|---|---|---|---|
| `/` ([`page.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/page.tsx)) | Overview cards, `TrafficChart`, `RiskPanel`, `AlertList`, Health card | `LoadingState` | Explicit empty banners when 0 rows | Explicit `ErrorState` showing actual HTTP/network message + retry | **None (`0`)** |
| `/traffic` ([`traffic/page.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/traffic/page.tsx)) | Sensor catalog selector, Forecast form, UTC history, `Wgs84Map` | Spinners & `LoadingState` | Honest `0 road segments` / `0/532 geocoded` notes | `ErrorState` on `404`/`422`/`503` (incl. `graph_wavenet`) | **None (`0`)** |
| `/risk` ([`risk/page.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/risk/page.tsx)) | Real sample selector, 12-feature risk scorer, SHAP chart, Anomaly feed | Async loading states | Honest empty anomaly/explanation banners | `ErrorState` on `422` validation or service outage | **None (`0`)** |
| `/assistant` ([`assistant/page.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/assistant/page.tsx)) | Multi-turn AI chat, Citations list, Tool payload accordion, Hybrid KB Search | `LoadingState` | Starter prompt `EmptyState` | Controlled `503` LLM unavailable banner & KB error alert | **None (`0`)** |
| `/scenarios` ([`scenarios/page.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/scenarios/page.tsx)) | Scenario simulator, Baseline/Modified diff, SHAP, Report builder & JSON/MD export | `LoadingState` | Honest empty guidance | `ErrorState` on `422` unsupported domain/scenario pairs | **None (`0`)** |
