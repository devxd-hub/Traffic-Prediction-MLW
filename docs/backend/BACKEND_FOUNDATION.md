# ROADGUARD — Backend Foundation Documentation (`C1–C4`)

**API Entry Point:** [`backend/app/main.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/main.py) (`create_app()`, `app`)  
**API Prefix:** `/api/v1` (OpenAPI `/api/v1/openapi.json`, Swagger UI `/api/v1/docs`)  
**Test Suite:** [`backend/tests/api/test_c1_c4_backend_foundation.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/tests/api/test_c1_c4_backend_foundation.py) (`4 passed in 0.72s`)

---

## 1. Architecture Layout (`C1`)

```text
backend/app/
├── main.py                  # FastAPI create_app() factory, lifespan startup/shutdown, CORS, Request-ID middleware
├── core/
│   ├── config.py            # Validated pydantic Settings loaded cleanly from env / .env
│   ├── logging.py           # Structured logger setup & credential/password masking
│   └── exceptions.py        # Global RoadguardAPIError, 422 RequestValidationError & HTTP error handlers
├── api/v1/
│   ├── router.py            # Aggregated /api/v1 router
│   └── routes/health.py     # GET /health, GET /system/info, POST /system/validate
├── schemas/
│   ├── common.py            # APIResponse[T], ErrorResponse, ResponseMeta, SafeIdentifier, UTCTimestamp, FiniteFloat
│   └── system.py            # HealthCheckData, SystemInfoData, FoundationValidationRequest/Response
├── database/                # Foundation package boundary (C5+ PostgreSQL/PostGIS & Alembic integration next)
├── models/                  # Persistence ORM package boundary (kept distinct from ML estimators in backend/app/ml/)
└── services/
    └── system_health.py     # Non-blocking ML/Qdrant/LLM/DB readiness checks
```

**Design Decisions:**
- **`pydantic.BaseModel` Settings instead of `pydantic-settings`:** `pydantic-settings` is not installed in the active Python `3.13.7` runtime, so [`Settings`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/core/config.py) validates all environment variables via `pydantic 2.12.5` + `python-dotenv 1.2.2` with zero extra dependencies.
- **Updated `pyproject.toml`:** Fixed `requires-python = ">=3.11"` (matching runtime `Python 3.13.7`), added verified Group A/B/C dependencies (`fastapi`, `uvicorn`, `httpx`, `sqlalchemy`, `alembic`, `psycopg2-binary`, `pymupdf`, `fastembed`, `qdrant-client`, `google-genai`, etc.), and moved optional packages (`osmnx`/`geopandas`/`shapely`, `paddleocr`/`pytesseract`, `pytest`/`ruff`/`mypy`) to `[project.optional-dependencies]`.
- **Non-Blocking Boot:** Startup succeeds offline even if external LLMs or databases are absent (`startup_strict_artifacts=false` default), while `/api/v1/health` surfaces honest `READY`, `DEGRADED`, `UNAVAILABLE`, or `CONFIGURED_NOT_CONNECTED` states plus blocked upstream capabilities (`graph_wavenet`, `road_network_osmnx`, `weather_telemetry_feed`).
- **Windows Sandbox Note:** Starlette `TestClient` uses AnyIO's blocking portal (`asyncio.ProactorEventLoop._make_self_pipe()` loopback `socketpair`), so FastAPI `TestClient` integration tests must run outside restricted loopback-blocked sandboxes (`BypassSandbox: true`).

---

## 2. Running the Backend Locally

```powershell
python -B -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
- Interactive Docs: `http://127.0.0.1:8000/api/v1/docs`
- Health Check: `GET http://127.0.0.1:8000/api/v1/health`
- Redacted Settings: `GET http://127.0.0.1:8000/api/v1/system/info`
