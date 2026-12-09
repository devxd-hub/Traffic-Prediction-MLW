# ROADGUARD — Frontend Overhaul Audit & Design Blueprint

**Document Purpose:** Architectural audit, capability triage, centralized design system specification, and page-by-page UX blueprint for the ROADGUARD editorial overhaul.  
**Target Visual Identity:** Warm Cream (`#FFF4DE`), Crisp White (`#FFFFFF`), Charcoal Black (`#202020`), Coral Red (`#FF4D4D`) — editorial, minimal, confident, information-dense, and scientific.  
**Reference Asset Note:** No `.pptx` / slide image files exist inside the repository filesystem (`e:\PROJECTS\ROADGUARD-1`); therefore, all visual tokens and layout hierarchy in this blueprint are derived strictly from the supplied brand palette, editorial specification, and verified application capabilities.  
**ML & Contract Protection Rule:** All Group A ML inference pipelines (`XGBoost`, `LogisticRegression`, `RandomForest`, `IsolationForest`, `SHAP`), preprocessing, artifacts, and FastAPI `/api/v1` contracts remain **100% unmodified**.

---

## 1. Existing Application & Product Capability Audit

### 1.1 Genuine Implemented Capabilities vs. Non-Existent Features
| Domain | Genuine Implementation Status | Honest UI Rule for Redesign |
|---|---|---|
| **Traffic History & Forecasting** | **LIVE (`XGBoost` `15m/30m/60m`)** across `532` verified sensors (`207` METR-LA + `325` PEMS-BAY; `25,536` ingested DB rows). | Prominent sensor selector, historical speed chart (`mph`), horizon controls, and forecast readout. |
| **Spatial Graph Traffic (`Graph WaveNet`, `DCRNN`, `STGCN`)** | **BLOCKED (`503 SERVICE_UNAVAILABLE`)** — `0/532` traffic sensors carry GPS coordinates (`road_id = Null`). | Do **not** build a highway node-graph map or primary spatial model switcher; keep `graph_wavenet` only as an explicit blocked-status option or diagnostic state. |
| **Accident-Risk Scoring (`NOT_CALIBRATED`)** | **LIVE** (`LogisticRegression` default + `RandomForest` + `XGBoost`) on 12 tabular scenario inputs (`accident_risk_prepared.csv` + custom overrides). | Display **relative propensity score (`0–100`)** with persistent `NOT_CALIBRATED` and `Hypothetical Scenario` badges; never label output as crash probability. |
| **Explainability (`SHAP`)** | **LIVE** (`LinearExplainer` / `TreeExplainer` via `RoadguardExplainer`). | Show ranked horizontal driver bars with explicit `Non-Causal Attribution (is_causal = false)` notice. |
| **Anomaly Detection** | **LIVE** (`IsolationForest`, `14+` DB events) distinguishing `NORMAL`, `STATISTICAL_ANOMALY`, and `SENSOR_OUTAGE_EXCLUDED`. | Show clean event feed and outage badge; never present anomalies as confirmed accidents (`is_confirmed_incident = false`). |
| **Geographic Risk Map (`SRID 4326`)** | **PARTIAL (MoRTH Centroids Only)** — `87` 2024 Indian city/state crash records (`road_id = Null`), `0` `road_segments`, `0/532` geocoded traffic sensors. | Render WGS84 coordinate plot honestly scoped to recorded MoRTH city/state centroids and any future `road_segments`, with clear separation between predicted risk and recorded crash aggregates. |
| **Weather Telemetry** | **UNAVAILABLE** — `0` real `weather_observations` rows. | Do **not** build a live weather widget or radar panel; weather exists strictly as a categorical scenario input (`Weather`: Clear/Rainy/Foggy/Stormy/Snowy) in 12-feature risk & counterfactual screens. |
| **Knowledge Retrieval & Citations** | **LIVE** (`Qdrant` `384`-d ONNX + `BM25` RRF across `37` documents / `1,849` chunks). | Prominent hybrid search & filterable source inspector (`laws_and_regulations`, `government_reports`, `road_safety_guidelines`, `research_papers`, `technical_documentation`) with page-level citations. |
| **AI Assistant** | **LIVE WHEN CONFIGURED** (`GeminiLLMProvider` + `RoadguardOrchestrator` + `ROADGUARD_TOOLS`; returns controlled `503` if key/network absent). | Conversational assistant displaying intent telemetry, selected tools, inline numbered citations, and clean `503` setup guidance when offline. |
| **Counterfactual Scenarios & Reports** | **LIVE** (`increased_rainfall`, `increased_traffic_volume`, `reduced_road_speed`, `temporary_road_disruption`; JSON + Markdown validated reports). | Two-column editorial simulator + comparison diff + validated JSON/Markdown preview & download. |
| **Authentication & Admin** | **LIVE (`C26–C27`)** — HS256 JWT login/register/logout in `Topbar.tsx`; `/admin/*` backend endpoints exist for RBAC/audit. | Retain clean Topbar authentication modal; no dedicated admin page needed until operator user-management UI is requested. |

### 1.2 Technical Audit of Current Frontend Stack
- **Framework:** Next.js `16.4.6` App Router (`React 19.3.0`, `TypeScript ^5`). Build requires `--webpack` on Windows (`@tailwindcss/turbopack@4.3.3` panic workaround in [`next.config.ts`](file:///e:/PROJECTS/ROADGUARD-1/frontend/next.config.ts)).
- **Styling:** Tailwind CSS `4.3.3` + custom classes in [`globals.css`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/globals.css) (`776` lines). Previously used dark neon palette (`#0a0f1c`, `#38bdf8`, `#34d399`, `backdrop-filter: blur(14px)`, `.panel-shape-rings`, `.panel::after` hover sweep, radial dot-grid background) and fallback `Inter` system font.
- **Icons & Charts:** `lucide-react@^1.84.0` + `recharts@^3.11.3` + custom interactive SVG map in [`Wgs84Map.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/components/Wgs84Map.tsx). No extra UI dependencies needed.
- **Data Layer:** Single typed API client [`frontend/src/lib/api.ts`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/lib/api.ts), async helper [`useAsyncAction.ts`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/lib/useAsyncAction.ts), and 1:1 backend contracts [`frontend/src/types/roadguard.ts`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/types/roadguard.ts) covered by [`tests/api-client-and-integration.test.ts`](file:///e:/PROJECTS/ROADGUARD-1/frontend/tests/api-client-and-integration.test.ts).

---

## 2. Current Page Inventory & Component Triage

### 2.1 Current Page Inventory
| Route | Source File | Current Purpose | Redesign Action |
|---|---|---|---|
| `/` | [`frontend/src/app/page.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/page.tsx) | System health, 4 KPI cards, traffic chart, risk snapshot, anomaly feed, component readiness | **Redesign** into Cream/Charcoal/Coral editorial executive workspace with crisp 4-KPI strip & 2-column visual hierarchy. |
| `/traffic` | [`frontend/src/app/traffic/page.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/traffic/page.tsx) | 532-sensor telemetry, XGBoost forecasting, WGS84 spatial hotspot map | **Redesign** controls, chart, sensor metadata readout, and WGS84 map onto white cards over warm cream canvas. |
| `/risk` | [`frontend/src/app/risk/page.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/risk/page.tsx) | 12-feature risk scorer, SHAP explanation drivers, IsolationForest detector & event log | **Redesign** form density, risk gauge bar, SHAP horizontal attribution bars, and anomaly log rows. |
| `/assistant` | [`frontend/src/app/assistant/page.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/assistant/page.tsx) | Multi-turn grounded AI orchestrator chat & hybrid Qdrant+BM25 knowledge search | **Redesign** split-pane editorial chat thread + structured citation cards + KB filter rail. |
| `/scenarios` | [`frontend/src/app/scenarios/page.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/scenarios/page.tsx) | Counterfactual baseline vs. scenario comparison + JSON/Markdown validated report generator | **Redesign** into crisp baseline-vs-modified comparison ledger + downloadable report previewer. |

### 2.2 Components to Retain (Preserve Logic & Contracts)
- [`frontend/src/lib/api.ts`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/lib/api.ts) — Retain 100% of request helpers, URL normalization, timeout/AbortController handling, JWT persistence, and `ApiClientError`.
- [`frontend/src/lib/useAsyncAction.ts`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/lib/useAsyncAction.ts) — Retain `formatApiErrorMessage` and `useAsyncAction`.
- [`frontend/src/types/roadguard.ts`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/types/roadguard.ts) — Retain 1:1 OpenAPI TypeScript interfaces without modification.
- [`frontend/tests/api-client-and-integration.test.ts`](file:///e:/PROJECTS/ROADGUARD-1/frontend/tests/api-client-and-integration.test.ts) — Retain all unit and live E2E integration assertions.
- [`frontend/src/app/components/AppShell.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/components/AppShell.tsx) — Retain `/health` & `/auth/me` lifecycle and `children` layout slot; update shell markup/classes during layout overhaul.

### 2.3 Components to Redesign (Keep Functionality, Replace Visual Layer)
- [`Sidebar.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/Sidebar.tsx) → High-contrast `#202020` editorial rail (or clean Cream/Charcoal surface) with crisp `#FF4D4D` active indicator pill, `16px–18px` icons, mobile drawer toggle, and single unified API readiness indicator.
- [`Topbar.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/Topbar.tsx) → Editorial `64px` top header with plain breadcrumb, concise route title, single status pill, and solid Charcoal/White Auth modal.
- [`MetricCard.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/components/MetricCard.tsx) → White `#FFFFFF` crisp bordered KPI card (`1px solid #E8DAC0`), restrained `16px` icon chip, tabular bold KPI figure, optional Charcoal/Coral trend pill, zero background blur or radial glow.
- [`StateBanner.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/components/StateBanner.tsx) → `LoadingState`, `ErrorState`, and `EmptyState` restyled with Cream/Coral/Amber editorial borders and accessible contrast (`>= 4.5:1`).
- [`TrafficChart.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/components/TrafficChart.tsx) → Recharts `AreaChart` updated to `#202020` charcoal observed series, `#FF4D4D` coral forecast marker/extension, `#E8DAC0` subtle horizontal grid, and `#202020` solid dark tooltip.
- [`RiskPanel.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/components/RiskPanel.tsx) → High-contrast editorial risk readout (`#202020` numerals, crisp segmented bar, `#FFEDD5` hypothetical tag, explicit `NOT_CALIBRATED` disclosure).
- [`ShapExplanationPanel.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/components/ShapExplanationPanel.tsx) → Clean ranked feature contribution rows (`#FF4D4D` positive risk push, `#202020` / `#5C5852` risk-reducing push) on crisp white cards with explicit non-causal banner.
- [`AlertList.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/components/AlertList.tsx) → Compact anomaly ledger with `#FF4D4D` coral dots for statistical anomalies, muted stone indicators for outage/normal rows, and clear `Not a Confirmed Incident` tag.
- [`Wgs84Map.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/components/Wgs84Map.tsx) → High-legibility light-cream/white SVG map canvas (`#FFF9EC` plot surface, `#202020` grid ticks, `#FF4D4D` crash circles, `#202020` predicted-only diamonds, crisp white inspector drawer).

### 2.4 UI Chrome & CSS Anti-Patterns to Remove
1. **Glassmorphism & Glow Effects:** Remove all `backdrop-filter: blur(...)`, `.panel-glow-mint/cyan/amber/indigo` blurred corner pseudo-elements, and neon `box-shadow` halos (`rgba(56, 189, 248, ...)`).
2. **Decorative Background Noise & Animations:** Remove `.panel::after` diagonal hover gloss sweep, `.panel-shape-rings` dashed corner ornaments, `.main-area` radial dot-grid wallpaper, pulsing `.tag-dot`, and staggered `card-enter` / `bar-rise` load keyframes.
3. **Gradient Text Fills:** Replace `background-clip: text` gradients on `h1` and `.risk-score` with solid `#202020` Charcoal Black typography.
4. **Internal Implementation Jargon in User Copy:** Remove milestone codes (`C22:`, `C32:`, `C33:`, `C34:`, `C35:`, `C36:`, `C37:`, `C38:`, `C39:`, `A27`, `A21`) and raw inline markdown backticks (`` `POST /api/v1/...` ``) from user-facing card headings and subtitles; move technical endpoint metadata into optional info tooltips or subtle monospace footers where helpful.
5. **Duplicate Status Chrome:** Consolidate redundant health pills across Sidebar, Topbar, and Overview hero into one clear global readiness pill in the shell and the component breakdown panel on `/`.

---

## 3. Proposed Navigation & Shell Architecture

### 3.1 Information Architecture (5 Focused Workspaces)
| Nav Item | Route | Icon (`lucide-react`, `18px`) | Primary Responsibility |
|---|---|---|---|
| **Overview** | `/` | `LayoutDashboard` | Live system readiness, headline telemetry & forecast KPIs, speed trend, latest risk/anomalies. |
| **Traffic & Map** | `/traffic` | `Activity` | 532-sensor catalog, history window queries, XGBoost `15m/30m/60m` forecasts, WGS84 crash aggregate map. |
| **Risk & Anomalies** | `/risk` | `ShieldAlert` | 12-feature scenario risk scoring (`NOT_CALIBRATED`), SHAP attributions, IsolationForest anomaly scorer & feed. |
| **AI & Knowledge** | `/assistant` | `BotMessageSquare` | Multi-turn AI Safety Orchestrator (`session_id` memory) + Qdrant/BM25 statutory & research corpus search. |
| **Scenarios & Reports** | `/scenarios` | `FileBarChart2` | Hypothetical baseline-vs-counterfactual comparison + validated JSON/Markdown report export. |

### 3.2 Shell Anatomy
- **Left Navigation Rail (`248px` desktop, Charcoal Black `#202020`):** Brand lockup (`ROADGUARD` wordmark + coral `#FF4D4D` square emblem), single flat workspace navigation list with Coral `#FF4D4D` active left bar/pill, and concise bottom API connection summary.
- **Sticky Topbar (`64px`, Warm Cream `#FFF4DE` / translucent-free solid strip with `1px solid #E8DAC0` bottom rule):** Responsive mobile menu trigger (`< 768px`), single breadcrumb + page title, active API readiness pill, and `Sign In` / authenticated user badge + Sign Out action.
- **Content Frame (`max-width: 1440px`):** `28px` desktop / `16px` mobile padding over Warm Cream `#FFF4DE` background, ensuring `#FFFFFF` primary panels pop effortlessly through crisp borders and negative space alone.

---

## 4. Page-by-Page Editorial Layout Blueprint

1. **Overview (`/`):**
   - **Header Row:** Crisp H1 (`Traffic & Safety Intelligence`) + single concise subtitle + primary `Refresh Telemetry` button (`.rg-btn-secondary`).
   - **Row 1 — 4-Column Editorial KPI Strip:** Observed/Forecast Speed (`mph`), Stored History Rows, Logged Anomaly Events (`X Flagged`), and System Readiness (`X/7 Ready`).
   - **Row 2 — Primary Analytical Split (`1.7fr : 1fr`):** Left: `TrafficChart` (`XGBoost` forecast extension on `#FFFFFF` card); Right: `RiskPanel` + compact quick-jump card to `/risk` and `/assistant`.
   - **Row 3 — Lower Operational Split (`1.5fr : 1fr`):** Left: `AlertList` (`IsolationForest` feed); Right: `Backend Component Health` 7-row readiness checklist.

2. **Traffic & Map (`/traffic`):**
   - **Row 1 (`5 : 7` split):** Left: Sensor & Forecast control card (`Dataset`, verified `Sensor ID` dropdown populated by `/traffic/sensors`, `Horizon`, optional UTC start/end, `Test Slice Index`, `Persist` toggle, primary Coral `Run Forecast` button) + active sensor metadata summary; Right: `TrafficChart` + forecast result card.
   - **Row 2 (`4 : 8` split):** Left: WGS84 Spatial Query form (`Bounding Box` / `Center Radius` mode toggle, decimal coordinate inputs, subtle `SRID 4326` + `0/532 geocoded` disclosure); Right: `Wgs84Map` plot + selected point inspector ledger.

3. **Risk & Anomalies (`/risk`):**
   - **Row 1 (`5 : 7` split):** Left: `Load Real Test Row` selector (`/risk/samples`) + clean 2-column 12-feature scenario inputs + `Predict Risk` (Coral `.rg-btn-primary`) & `Explain Risk (SHAP)` (Charcoal `.rg-btn-secondary`); Right: stacked `RiskPanel` (`NOT_CALIBRATED`) and `ShapExplanationPanel` (`Non-Causal`).
   - **Row 2 (`5 : 7` split):** Left: `Anomaly Scoring` controls (dataset, sensor ID, test index, persist toggle); Right: scrollable `AlertList` synced cleanly with newest detection.

4. **AI & Knowledge (`/assistant`):**
   - **Main Split (`7 : 5`):**
     - Left: Grounded AI Chat Workspace — sticky header with session chip & `New Session` button, Cream `#FFF9EC` user bubbles & crisp `#FFFFFF` assistant cards with intent/tool badges, collapsible structured payload drawer, numbered citation block, and sticky bottom prompt bar.
     - Right: Hybrid Knowledge Search Workspace — query input, canonical Qdrant category dropdown (`laws_and_regulations`, `government_reports`, `road_safety_guidelines`, `research_papers`, `technical_documentation`), `Top K` selector, Charcoal search button, and ranked excerpt cards with source/page tags.

5. **Scenarios & Reports (`/scenarios`):**
   - **Row 1 (`4 : 8` split):** Left: Scenario Simulator (`accident_risk` 12-feature row vs. `traffic_forecasting` 12-step window, scenario type, conditional speed delta); Right: Baseline vs. Modified comparison header (`HYPOTHETICAL` badge), 3-metric delta strip, `Modified Input Features` diff table, nested `ShapExplanationPanel`, citations, and limitations box.
   - **Row 2 (`4 : 8` split):** Left: Report Domain selector (`traffic_forecasting`, `accident_risk`, `anomaly_detection`, `scenario_comparison`, `general_road_safety`) + `Generate & Validate Report`; Right: Validation status pill (`PASSED`/`WARNINGS`), JSON & Markdown download buttons, structured overview card, citations list, and collapsible Markdown preview.

---

## 5. Centralized Design System & Tokens

Implemented centrally in [`frontend/src/styles/design-system.ts`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/styles/design-system.ts), [`frontend/src/styles/tokens.css`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/styles/tokens.css), and loaded via `Plus_Jakarta_Sans` in [`frontend/src/app/layout.tsx`](file:///e:/PROJECTS/ROADGUARD-1/frontend/src/app/layout.tsx).

### 5.1 Color Tokens
| Role | Token | Hex | Usage |
|---|---|---|---|
| **Coral Red (Accent)** | `--rg-coral` / `brand.coralRed` | `#FF4D4D` | Primary CTAs, forecast trajectory line, active nav marker, critical anomaly/alert highlights |
| **Coral Hover / Tint** | `--rg-coral-hover` / `--rg-coral-tint` | `#E63E3E` / `#FFE8E8` | Button hover states and accessible alert callout backgrounds |
| **Warm Cream (Canvas)** | `--rg-cream` / `surfaces.canvas` | `#FFF4DE` | App canvas background and subtle header wash |
| **Cream Elevated / Muted** | `--rg-cream-elevated` / `--rg-cream-muted` | `#FFF9EC` / `#F5E7CC` | Secondary nested cards, plot backgrounds, warm borders |
| **Charcoal Black (Ink/Anchor)** | `--rg-charcoal` / `brand.charcoalBlack` | `#202020` | Primary typography, navigation rail, secondary CTAs, observed data series, tooltips |
| **Muted Stone Ink** | `--rg-ink-muted` / `--rg-ink-subtle` | `#5C5852` / `#78716A` | Subtitles, metadata labels, axis ticks, placeholders |
| **Pure White (Surface)** | `--rg-white` / `surfaces.surfacePrimary` | `#FFFFFF` | Primary elevated cards, form inputs, modal surface |
| **Default Hairline Border** | `--rg-border-default` | `#E8DAC0` | Crisp 1px card & input borders |
| **Semantic Statuses** | `ready` / `degraded` / `unavailable` / `hypothetical` | `#16A34A` / `#D97706` / `#FF4D4D` / `#EA580C` | Paired with high-contrast tinted pills (`#DCFCE7`, `#FEF3C7`, `#FFE8E8`, `#FFEDD5`) |

### 5.2 Typography Scale (`Plus Jakarta Sans` Single Family)
- **Primary Font:** `var(--font-plus-jakarta), "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif` (weights `400`, `500`, `600`, `700`, `800`).
- **Monospace (Telemetry IDs/Timestamps/Versions only):** System `ui-monospace` stack.
- **Scale:** Display `32px/1.15`, H1 `26px/1.2`, H2 `20px/1.3`, H3 `16px/1.35`, KPI Numeral `30px/1.1`, Body `14px/1.55`, Body Small `13px/1.5`, Caption `12px/1.4`, Overline `11px/1.2` (`+0.08em`).

### 5.3 Spacing, Radii, Shadows & Motion
- **Spacing:** `4px` base grid (`4 / 8 / 12 / 16 / 24 / 32 / 48px`); `20px` card padding; `20px` grid gap.
- **Border Radius:** `6px` xs, `8px` sm (inputs/buttons), `12px` md (nested cards), `16px` lg (main cards), `9999px` pill badges.
- **Shadows:** Flat crisp borders paired with restrained `0 2px 6px rgba(32, 32, 32, 0.04)` card elevation and `0 6px 16px rgba(32, 32, 32, 0.08)` interactive hover elevation.
- **Motion:** Only `120ms` / `180ms` color/border transitions (`cubic-bezier(0.2, 0, 0, 1)`), automatically disabled under `@media (prefers-reduced-motion: reduce)`.

---

## 6. Reusable Component Architecture (Overhaul Target)
1. **Foundation Layer (`frontend/src/styles/`):** `design-system.ts` (JS tokens for Recharts/SVG/props) + `tokens.css` (CSS variables & `.rg-*` primitives).
2. **Shell Layer (`frontend/src/app/`):** `AppShell.tsx`, `Sidebar.tsx` (with mobile slide-over drawer), `Topbar.tsx` (with editorial Auth modal).
3. **UI Primitives (To Extract in Overhaul Phase):** `Card` / `Panel`, `Button` (`primary` | `secondary` | `outline` | `ghost`), `StatusBadge` (`ready` | `degraded` | `coral` | `hypothetical` | `neutral`), and `StateBanner` (`LoadingState`, `ErrorState`, `EmptyState`).
4. **Domain Components (`frontend/src/app/components/`):** `MetricCard`, `TrafficChart`, `Wgs84Map`, `RiskPanel`, `ShapExplanationPanel`, `AlertList`.
5. **Service & Contract Layer (`frontend/src/lib/`, `frontend/src/types/`):** Preserved untouched.

---

## 7. Responsive Breakpoints & Behavior
| Breakpoint | Width | Layout Rules |
|---|---|---|
| **Mobile Narrow** | `< 640px` (`sm`) | Single-column stack for all KPI cards, forms, charts, and map; collapsible slide-over navigation drawer; horizontal scroll wrapper on code/JSON previews. |
| **Tablet / Narrow Desktop** | `640px–1023px` (`md`) | 2-column KPI grid; full-width stacked chart/form cards (`1fr`); persistent collapsed or drawer sidebar (`<= 768px`). |
| **Standard Desktop** | `1024px–1279px` (`lg`) | Full `248px` left rail + `12`-column editorial grid (`5:7`, `4:8`, `7:5` splits). |
| **Wide Desktop** | `>= 1280px` (`xl`/`xxl`) | Centered `1440px` max-width workspace with generous `#FFF4DE` breathing room around `#FFFFFF` cards. |

---

## 8. Backend API Dependencies Matrix (`/api/v1`)
- **Shell:** `GET /health`, `POST /auth/register`, `POST /auth/login`, `GET /auth/me`, `POST /auth/logout`
- **Overview (`/`):** `GET /health`, `GET /traffic/history`, `POST /traffic/forecast`, `GET /risk/samples`, `GET /anomalies/events`
- **Traffic & Map (`/traffic`):** `GET /traffic/sensors`, `GET /traffic/history`, `POST /traffic/forecast`, `GET /risk/hotspots`
- **Risk & Anomalies (`/risk`):** `GET /risk/samples`, `POST /risk/predict`, `POST /risk/explain`, `POST /anomalies/detect`, `GET /anomalies/events`
- **AI & Knowledge (`/assistant`):** `POST /ai/chat`, `POST /knowledge/search`
- **Scenarios & Reports (`/scenarios`):** `GET /risk/samples`, `GET /traffic/window`, `POST /scenarios/simulate`, `POST /reports/generate`

---

## 9. Known Functional Limitations Preserved in UI Design
1. `0/532` `METR-LA`/`PEMS-BAY` sensors have GPS coordinates (`road_id = Null`), so spatial graph models (`graph_wavenet`) remain blocked (`503`).
2. Operational weather ingestion is unavailable (`weather_observations = 0`).
3. Accident-risk outputs are **uncalibrated relative scores (`NOT_CALIBRATED`)**, anomaly events carry `is_confirmed_incident = false`, and SHAP drivers carry `is_causal = false`.
4. `/ai/chat` requires backend `GEMINI_API_KEY` / `GOOGLE_API_KEY` and outbound network connectivity (`503` surfaced gracefully offline).
5. Windows frontend production builds require `npx next build --webpack` due to the upstream `@tailwindcss/turbopack@4.3.3` loader IPC issue.
