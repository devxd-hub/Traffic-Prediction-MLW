# ROADGUARD Frontend

Next.js (App Router) dashboard for ROADGUARD traffic forecasting, accident-risk scoring, anomaly detection, explainability, scenario simulation, and grounded RAG safety intelligence.

## Routes

- `/` — Overview dashboard (backend health, traffic summary, risk & alerts)
- `/traffic` — Traffic history, forecasts, and spatial sensor view
- `/risk` — Scenario-based accident risk scoring, SHAP explanations, anomalies, and WGS84 map
- `/assistant` — Grounded AI chat and hybrid knowledge-base search
- `/scenarios` — Scenario comparison and generated safety reports

## Configuration

Set `NEXT_PUBLIC_API_BASE_URL` if the backend runs somewhere other than the default:

```env
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000/api/v1
```

## Development

```bash
npm install
npm run dev      # http://localhost:3000
npm run lint     # ESLint
npx tsc --noEmit # TypeScript check
npm run build    # Production build
```

UI styling uses **Plus Jakarta Sans** with design tokens defined in `src/styles/tokens.css`.
