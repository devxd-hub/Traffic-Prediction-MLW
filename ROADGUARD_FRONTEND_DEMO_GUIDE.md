# ROADGUARD — Frontend Architecture, Tags, Labels & Live Demo Guide

> Comprehensive reference explaining every page, UI tag, badge, label, epistemic disclaimer, and responsive design feature of the ROADGUARD Next.js frontend, plus a step-by-step live demonstration and ML Workshop viva guide.

---

## 1. Frontend Architecture Overview

The ROADGUARD frontend lives in `Traffic-Prediction-MLW/frontend/` and is built with:

- **Framework:** Next.js 16 (App Router) + TypeScript
- **Styling:** Tailwind CSS v4 + custom design tokens (`frontend/src/styles/tokens.css`) in a **Memphis / postmodern** visual system
- **Typography:** `Bricolage Grotesque` (display headings & wordmark) + `DM Sans` (body, labels & UI) via `next/font/google`
- **Charts:** Recharts (responsive line/bar/area visualizations with interactive tooltips)
- **Icons:** `lucide-react` + bespoke self-contained inline SVG illustrations
- **Motion:** Pure CSS keyframes (`rg-drift`, `rg-spin`, `rg-bob`, `rg-sway`) respecting `prefers-reduced-motion` — zero JS animation libraries
- **API Client:** Single typed client at `frontend/src/lib/api.ts` targeting `NEXT_PUBLIC_API_BASE_URL` (configured in `frontend/.env.local` as `http://127.0.0.1:8000/api/v1`)

### Route Map & Backend Data Sources

| Route | View Name | Query Params | Live FastAPI Endpoints | Purpose |
|---|---|---|---|---|
| `/landing` | Landing Showcase | — | `/traffic/history`, `/anomalies/events`, `/risk/samples` (in `DashboardPreview`) | Marketing/product showcase explaining ML + RAG + LLM pillars |
| `/` | Overview | — | `/health`, `/traffic/history`, `/traffic/forecast`, `/risk/samples`, `/anomalies/events` | Real-time operational snapshot, System Readiness, and workspace directory |
| `/traffic` | Traffic Intelligence | — | `/traffic/sensors`, `/traffic/history`, `/traffic/window`, `/traffic/forecast`, `/risk/hotspots` | Per-sensor historical telemetry & XGBoost horizon forecasts |
| `/risk` | Risk & Anomalies | `?view=risk\|anomalies\|geo\|explain` | `/risk/samples`, `/risk/predict`, `/risk/explain`, `/anomalies/detect`, `/anomalies/events`, `/risk/hotspots` | Accident propensity scoring, anomaly events, WGS84 hotspots, SHAP explanations |
| `/assistant` | AI & Knowledge | `?panel=chat\|knowledge` | `/ai/chat`, `/knowledge/search` | Gemini LLM assistant with tool calling + local hybrid RAG knowledge search |
| `/scenarios` | Scenarios & Reports | `?tab=scenarios\|reports` | `/scenarios/simulate`, `/reports/generate`, `GET /reports` | Counterfactual what-if simulations & DB-persisted validated reports |

> **Important Distinction:** Only the decorative diagrams and vector previews inside `/landing` (outside `DashboardPreview`'s live fetches) are explicitly marked **Illustrative / Demo**. Every operational dashboard route (`/`, `/traffic`, `/risk`, `/assistant`, `/scenarios`) uses **zero mock fallbacks** — if the backend is offline or a feature is unavailable, the UI honestly reports `OFFLINE` / `Unavailable`.

### Live Database & Knowledge Store Footprint

When connected to the local SQLite database (`data/roadguard_local.db`) and embedded Qdrant vector store (`data/knowledge/storage.sqlite`), the frontend surfaces real counts:

| Store / Table | Verified Records |
|---|---|
| `traffic_observations` | `25,536` rows (METR-LA & PEMS-BAY sensor speeds) |
| `accident_records` | `87` rows (MoRTH 2024 India aggregates) |
| `anomaly_events` | `14` rows |
| `predictions` | `11` rows |
| `explanations` | `17` rows |
| `knowledge_documents` | `37` rows |
| Qdrant Vector Index | `1,849` embedded points (`BAAI/bge-small-en-v1.5` + BM25 + `ms-marco-MiniLM-L-6-v2` reranker) |

---

## 2. Color & Visual Token System

Defined in `frontend/src/styles/tokens.css`, every color carries a **consistent semantic meaning** across both the landing page and the dashboard:

| Token / Hex | Name | Semantic Meaning in UI |
|---|---|---|
| `#F5EFE2` | Warm Cream | Primary workspace / page background canvas |
| `#17140D` | Near-Black Ink | Typography, `2px–3px` solid outlines, hard offset shadows (no blur) |
| `#78008F` | Brand Purple | ROADGUARD identity, primary actions, ML forecasts, SHAP highlights |
| `#6B5BE6` | Secondary Violet | Hypothetical scenarios, secondary decorative accents, knowledge links |
| `#12B3A4` | Teal | Healthy / READY / ONLINE states, observed traffic speeds, risk-reducing (`−`) SHAP values |
| `#FF5B57` | Coral | OFFLINE / ERROR states, accident risk, anomalies, risk-increasing (`+`) SHAP values |
| `#FFC531` | Mustard | Active sidebar highlight, warnings, DEGRADED / CONNECTING states, forecast markers |
| `#3AA0FF` | Sky Blue | RAG retrieved evidence, citations, weather & environmental context |

### Layout Shell & Signature Visual Rules

- **Collapsible Dark Sidebar (`244px` ↔ `76px`):** Houses the ROADGUARD brand block, section labels (`WORKSPACE`), icon-aligned navigation links, active yellow/cream pill highlight, collapse/expand toggle with icon-only tooltips when collapsed, and bottom API v1 status widget. On mobile (`≤ 768px`), it turns into a slide-over drawer.
- **Top Navigation Bar:** Shows the breadcrumb (`ROADGUARD > <Section>`), quick links (`Traffic`, `Risk & SHAP`, `AI & RAG`, `Reports`), live connection status badge (`ONLINE` / `OFFLINE` / `CONNECTING` / `ERROR`), and `Sign In` button.
- **Hard Offset Shadows & Thick Outlines:** Cards and candy-pill buttons use `2px–3px` solid `#17140D` borders and flat offset shadows (`5px 5px 0` / `8px 8px 0`) that press down on hover (`translate(2px, 2px)`).
- **Animated Memphis Confetti (`MemphisDecor.tsx`):** 9 self-contained inline SVGs (triangle, quarter-arc, dotted circle, plus-sign, squiggle line, half-circle, dot, zigzag, striped circle) with `pointer-events: none` and low `z-index` so they never block clicks or cause horizontal overflow.

---

## 3. Complete Guide to Tags, Badges, Labels & Disclaimers

The ROADGUARD UI uses explicit tags and epistemic disclaimers so users (and viva examiners) never confuse a statistical score with a guaranteed probability, an outage with an accident, or a generated narrative with a raw model prediction.

### 3.1 Connection, Health & Data Freshness Tags

| Badge / Label | Color | Exact Meaning |
|---|---|---|
| `HEALTHY` / `READY` / `ONLINE` / `OK` | Teal | Service or API endpoint responded successfully and passed startup validation. |
| `CONNECTING` / `DEGRADED` / `WARNINGS` | Mustard | Service is reachable but partially limited (e.g., optional component pending) or currently reconnecting. |
| `OFFLINE` / `UNAVAILABLE` / `ERROR` / `FAILED` | Coral | FastAPI backend is unreachable or a specific request/model returned an error. Never faked as `ONLINE`. |
| `CONFIGURED_NOT_CONNECTED` | Mustard / Muted | Component is wired in config (e.g., PostgreSQL/PostGIS in local SQLite mode) but intentionally not active; fallback is running. |
| `Cached · <time>` / `Cached / Stale` | Mustard | Displaying the last verified response while a new refresh is pending or failed. |
| `Updated · <time>` | Teal / Muted | Timestamp of the most recent successful backend fetch. |
| `Awaiting traffic data` / `Forecast unavailable` / `No risk assessment available` / `No anomaly observations available` | Neutral | Honest empty states shown instead of misleading dashes (`—`) or fake zeros (`0`). |

### 3.2 Traffic Intelligence Tags (`/traffic`)

| Tag / Label | Meaning & Why It Matters |
|---|---|
| `Observed Speed (mph)` | Actual stored sensor measurements from METR-LA / PEMS-BAY (`traffic_observations`). |
| `XGBoost Forecast (+15m / +30m / +60m)` | Predicted speed output from the active trained XGBoost horizon model. |
| `12-Step Input Sequence (mph)` | The 12 × 5-minute (60-minute) historical window feeding the forecast model. |
| `Missing observation(s) preserved as gaps` | Null timestamps are **not** silently interpolated or replaced with zero; charts leave visible gaps. |
| `outage-zero point(s)` / `Zero-Outage` | Literal `0 mph` readings caused by sensor outages, visually distinguished from real standstill traffic. |
| `0 / 532` · `GPS Pending` / `Coordinates Unavailable` | METR-LA (207 sensors) and PEMS-BAY (325 sensors) lack GPS coordinates in the source data (`road_id = null`). |
| `Graph WaveNet (GPS Pending)` | Spatial graph forecasting model intentionally kept blocked until valid sensor coordinates & road-network edges exist. |

### 3.3 Accident Risk & Explainable AI Tags (`/risk?view=risk|explain`)

| Tag / Label | Meaning & Why It Matters |
|---|---|
| `Scenario-based propensity score — NOT an accident probability` | Core scientific disclaimer: the output ranks relative scenario propensity; it is **not** a calibrated real-world crash percentage. |
| `Uncalibrated (NOT_CALIBRATED)` | Model output has not undergone probability calibration (e.g., Platt/isotonic scaling) against base population rates. |
| `Hypothetical Scenario` / `Evaluated Input` | Marks whether the prediction came from user-edited scenario fields or a stored held-out test sample. |
| `None (non-geocoded tabular input)` | Reminds users that tabular accident risk inputs do not carry latitude/longitude coordinates. |
| `Model Limitations:` | Surface-level disclosure panel listing known dataset and modeling constraints. |
| `Non-Causal Attribution` | Labels SHAP waterfall/bar plots — shows feature contribution to the model's score, **not** proof of real-world causation. |
| Coral `+` bar vs. Teal `−` bar | Coral `+` features push the propensity score **upward**; Teal `−` features push it **downward**. |

### 3.4 Anomaly Detection & Geospatial Tags (`/risk?view=anomalies|geo`)

| Tag / Label | Meaning & Why It Matters |
|---|---|
| `STATISTICAL_ANOMALY` / `POSSIBLE_TRAFFIC_DISRUPTION` | Isolation Forest / LOF / Autoencoder flagged a pattern deviating significantly from baseline stats. |
| `SENSOR_OUTAGE_EXCLUDED` | Zero-speed sensor drop excluded from disruption alerts so hardware outages aren't misreported as crashes. |
| `NORMAL` | Observation falls within expected baseline behavior. |
| `Unconfirmed signal (not a crash)` | Statistical traffic anomaly does **not** confirm a physical accident occurred. |
| `Unmapped (0/532 geocoded)` | Traffic sensors are not placed on the map because they lack verified coordinates. |
| `SRID 4326` (WGS84) | Standard geographic coordinate reference system used for real MoRTH India 2024 state/city centroids (SQLite Haversine fallback). |
| **Purple Diamond:** `Predicted Risk Only` | Spatial marker showing model-predicted risk without confirmed historical crash aggregation. |
| **Coral Circle:** `Verified Historical Crash Aggregate` | Real aggregated MoRTH 2024 historical accident records mapped to WGS84 centroids. |
| **Teal Circle:** `Mapped Road Segment` | Road segment geometry with verified coordinates. |

### 3.5 AI Assistant & RAG Knowledge Tags (`/assistant`)

Every AI Assistant response enforces a **3-block epistemic separation** so users can visually verify where each claim comes from:

1. **Block 1 — `Model Output & Telemetry` (Purple border):** Exact structured numbers returned by ML/DB tools (never paraphrased by the LLM into fake figures).
2. **Block 2 — `Retrieved Evidence (RAG)` (Sky Blue border):** Verbatim document titles, sources, and passages retrieved from the local Qdrant + BM25 hybrid index.
3. **Block 3 — `LLM-Generated Explanation` (Cream card + Teal `Synthesized Narrative` pill):** Natural-language synthesis generated by `gemini-3.5-flash-lite` grounded strictly in Blocks 1 and 2.

Additional AI & RAG badges:

| Tag / Label | Meaning |
|---|---|
| `intent=<name> (<confidence>)` | Orchestrator's classified user intent and confidence score determining which tools ran. |
| `Invalid Citations Filtered` | Post-generation guardrail that strips any citation the LLM invented that wasn't present in the retrieved chunks. |
| `laws_and_regulations` | RAG document category for statutory acts, rules, and speed/safety regulations. |
| `government_reports` | Official ministry/agency reports (e.g., MoRTH road-accident publications). |
| `road_safety_guidelines` | Engineering design codes, audit manuals, and intervention standards. |
| `research_papers` | Academic studies on traffic forecasting, risk modeling, and safety interventions. |
| `technical_documentation` | System methodology and pipeline documentation. |

### 3.6 Scenarios & Reports Tags (`/scenarios`)

| Tag / Label | Meaning |
|---|---|
| `HYPOTHETICAL COUNTERFACTUAL` | Compares a baseline ML prediction against a user-perturbed what-if input (delta shown side by side). |
| `Validation: PASSED` | Generated report passed structural, citation, and numerical consistency checks. |
| `Validation: WARNINGS` | Report generated with non-blocking caveats (e.g., uncalibrated score or missing optional context). |
| `JSON` / `Markdown` export | One-click download controls for structured (`JSON`) or human-readable (`Markdown`) validated reports. |
| Persisted Archive (`GET /reports`) | Lists reports saved in the SQLite database across browser sessions. |

---

## 4. Responsive Design & Accessibility Features

Tested and styled across **6 viewport widths**:

- **Large Desktop (`1440px+`) & Laptop (`1366px`):** Full 2-column dashboard layout, 4-up equal-height KPI row, expanded `244px` sidebar.
- **Tablet Landscape (`1024px`) & Tablet (`768px`):** Metric cards wrap neatly to 2 columns; chart panels remain full-width and legible.
- **Mobile (`390px`) & Small Mobile (`360px`):** Sidebar collapses into a responsive drawer, cards stack cleanly in 1 column, topbar avoids overflow, zero horizontal scrolling.

Accessibility & polish details:
- Semantic HTML landmarks, `<fieldset>`/`<legend>` grouping for the 12-feature accident-risk input form.
- Keyboard-accessible controls with visible focus rings.
- `prefers-reduced-motion` pauses decorative CSS animations for users sensitive to motion.
- Custom empty-state vector (`EmptyTrafficSensorVector` SVG) shown in `TrafficChart.tsx` instead of misleading empty axes when no records match a query.

---

## 5. Step-by-Step Live Demonstration Script (5–7 Minutes)

Follow this sequence during your project presentation or ML Workshop viva.

### Step 1 — `/landing` (Product Story & Architecture — 45 sec)
- Open `http://localhost:3000/landing`.
- **Point out:** The Memphis-inspired visual system (warm cream canvas, thick outlines, hard offset shadows, animated CSS-only shapes), the three pillars (**Machine Learning**, **RAG**, **LLM**), and the 5-step pipeline diagram (`Data Collection → Preparation → ML → RAG → Interpretation`).
- **Say:** *"The landing page introduces ROADGUARD's three engines. Notice that illustrative diagrams are clearly labeled, while the live Dashboard Preview card pulls real records directly from FastAPI."*

### Step 2 — `/` (Operational Overview & Readiness — 45 sec)
- Click **Open Dashboard** → `/`.
- **Point out:** The dark collapsible sidebar, topbar `ONLINE` badge, the 4 equal-height KPI cards (`Latest Traffic Measurement`, `XGBoost Forecast (+15m)`, `Latest Risk Score`, `Anomaly Events`), and the **System Readiness** panel.
- **Say:** *"Every metric here comes straight from our FastAPI backend, SQLite database (25,536 traffic rows), trained ML models, and local Qdrant index (1,849 points). If the backend stops, the UI honestly flips to OFFLINE rather than showing fake data."*

### Step 3 — `/traffic` (Real Sensor Telemetry & XGBoost Forecasting — 1 min)
- Navigate to **Traffic** in the sidebar.
- Switch dataset (`METR-LA` / `PEMS-BAY`), pick a sensor, adjust horizon (`15m` / `30m` / `60m`), and click refresh/predict.
- **Point out:** Observed speed vs. XGBoost forecast trajectory, preserved gaps for missing observations, outage-zero labeling, and the `0 / 532 GPS Pending` card.
- **Say:** *"We keep Graph WaveNet intentionally blocked because METR-LA and PEMS-BAY don't supply sensor GPS coordinates—instead of inventing locations, ROADGUARD surfaces that limitation honestly while running verified XGBoost forecasting."*

### Step 4 — `/risk` (Risk Scoring, SHAP, Anomalies & WGS84 Hotspots — 1.5 min)
- Visit **Risk & Anomalies** (`/risk`) and walk through its 4 views:
  1. **Risk:** Submit a grouped 12-feature scenario; highlight the `NOT_CALIBRATED` badge and `"NOT an accident probability"` disclaimer.
  2. **Explain (SHAP):** Show the coral `+` (risk-increasing) vs. teal `−` (risk-reducing) feature bars with `Non-Causal Attribution`.
  3. **Anomalies:** Show `STATISTICAL_ANOMALY` vs. `SENSOR_OUTAGE_EXCLUDED` and `"Unconfirmed signal (not a crash)"`.
  4. **Geo / Hotspots:** Show real MoRTH 2024 India WGS84 (`SRID 4326`) aggregates and explain why unmapped traffic sensors are excluded from the map.
- **Say:** *"This page demonstrates scientific rigor: we never turn an uncalibrated propensity score into a fake percentage, never confuse a sensor outage with an accident, and distinguish non-causal SHAP attributions from causation."*

### Step 5 — `/assistant` (Local Hybrid RAG + Gemini LLM — 1.5 min)
- Open **AI & Knowledge** (`/assistant`).
- **Demo A — Knowledge Search (`?panel=knowledge`):** Query e.g. `"speed limit guidelines highway intersection"` — show instant local hybrid retrieval (Qdrant vector + BM25 + cross-encoder reranker) with category badges (`road_safety_guidelines`, `laws_and_regulations`, etc.). Mention this works **even without an LLM API key**.
- **Demo B — AI Chat (`?panel=chat`):** Ask a question combining ML & safety knowledge, e.g. `"What are the main factors contributing to accident risk and what road safety guidelines address them?"`.
- **Point out the 3-block separation:** Purple **Model Output & Telemetry**, Sky Blue **Retrieved Evidence (RAG)**, Cream **LLM-Generated Explanation** with the Teal `Synthesized Narrative` pill, plus `intent=` tag and `Invalid Citations Filtered` guardrail.
- **Say:** *"The LLM cannot fabricate numbers or citations—every claim is visually separated into raw tool output, retrieved evidence, and synthesized narrative."*

### Step 6 — `/scenarios` (Counterfactual Simulation & Validated Reports — 1 min)
- Open **Scenarios & Reports** (`/scenarios`).
- **Scenarios tab:** Perturb 1–2 features (e.g., weather/lighting/traffic density) and run simulation → show baseline vs. `HYPOTHETICAL COUNTERFACTUAL` delta.
- **Reports tab:** Generate a validated report → show `Validation: PASSED` (or `WARNINGS`), export as `JSON` / `Markdown`, and point out the DB-persisted archive loaded via `GET /reports`.
- **Say:** *"Scenarios let decision-makers test what-if conditions directly against the trained model, and reports bundle ML outputs with RAG citations into auditable, database-persisted documents."*

---

## 6. Likely ML Workshop Viva Questions & Crisp Answers

| Question | Strong Answer |
|---|---|
| **Why does it say `NOT_CALIBRATED` / "NOT an accident probability"?** | Because our tabular risk models output uncalibrated propensity scores that rank scenarios relative to each other. Without probability calibration against real population base rates, calling a score "72% chance of crash" would be scientifically misleading. |
| **Why is Graph WaveNet blocked (`0 / 532 GPS Pending`)?** | Source datasets METR-LA and PEMS-BAY provide sensor IDs without verified latitude/longitude coordinates (`road_id = null`). Rather than synthesizing fake coordinates, we enforce data-integrity gates and keep XGBoost sensor forecasting active. |
| **Does RAG work without an internet connection or LLM key?** | Yes. Embeddings (`BAAI/bge-small-en-v1.5`), Qdrant storage (`1,849` points), BM25 keyword search, and the cross-encoder reranker (`ms-marco-MiniLM-L-6-v2`) all run 100% locally via ONNX. The Gemini API key is only needed for `/ai/chat` natural-language synthesis. |
| **What happens if the backend goes down during use?** | Every operational dashboard route avoids mock fallbacks. The UI immediately switches to `OFFLINE`, shows the exact unreachable API URL, preserves cached data where clearly tagged `Cached / Stale`, and provides a working **Retry Connection** action. |
| **How do you prevent the LLM from hallucinating statistics or citations?** | Through three layers: (1) Pydantic-validated tool calling supplies exact ML/DB outputs, (2) post-generation citation filtering strips ungrounded citations (`Invalid Citations Filtered`), and (3) the UI displays raw model output, retrieved RAG passages, and the LLM narrative in three visually separate blocks. |
| **How are missing values and sensor outages handled?** | Missing timestamps stay visible as gaps (`Missing observation(s) preserved as gaps`), and zero-speed sensor dropouts are tagged `SENSOR_OUTAGE_EXCLUDED` so they are never conflated with real traffic standstills or accidents. |

---

## 7. Quick-Start & Verification Reference

### Backend (`Traffic-Prediction-MLW/.env`)
Ensure your local gitignored `.env` contains a valid key (never commit real secrets):
```env
GEMINI_API_KEY=<your-api-key>
ROADGUARD_LLM_MODEL=gemini-3.5-flash-lite
ROADGUARD_CORS_ORIGINS=["http://localhost:3000","http://127.0.0.1:3000"]
```

Start FastAPI backend (port `8000`):
```powershell
cd Traffic-Prediction-MLW
python -B -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```
- Health check: `http://127.0.0.1:8000/api/v1/health`
- Swagger docs: `http://127.0.0.1:8000/api/v1/docs`

### Frontend (`Traffic-Prediction-MLW/frontend/.env.local`)
```env
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000/api/v1
```

Start Next.js frontend (port `3000`):
```powershell
cd Traffic-Prediction-MLW\frontend
npm run dev
```
- Dashboard: `http://localhost:3000`
- Landing showcase: `http://localhost:3000/landing`

### Verification Suite
```powershell
cd Traffic-Prediction-MLW\frontend
$env:ROADGUARD_LIVE_API_URL="http://127.0.0.1:8000/api/v1"
node --experimental-strip-types --test tests/api-client-and-integration.test.ts
```
