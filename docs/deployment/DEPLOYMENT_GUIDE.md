# ROADGUARD — Production Deployment Guide (`C47–C49`)

## 1. Deployment Architecture Evaluation

ROADGUARD consists of four decoupled services suitable for single-node Docker Compose, cloud VMs, or managed containers:

| Component | Recommended Hosting | Compute / Memory Footprint | Persistence / Artifacts |
|---|---|---|---|
| **FastAPI Backend (`backend/Dockerfile`)** | Cloud Run / ECS Fargate / VM + Gunicorn/Uvicorn | **2–4 vCPU, 4–8 GiB RAM** (loaded XGBoost/SHAP/ONNX FastEmbed runtime) | Read-only `./models` & `./datasets/processed` (~50–300 MB) + RW `./data/knowledge` |
| **Next.js Frontend (`frontend/Dockerfile`)** | Cloud Run / Node server / Vercel (static + SSR) | **1–2 vCPU, 1–2 GiB RAM** | Stateless build (`npx next build --webpack`) |
| **PostgreSQL 17 + PostGIS 3.5** | Managed PostgreSQL + PostGIS (RDS / Cloud SQL) or container | **2 vCPU, 2–4 GiB RAM** | Persistent SSD volume (`roadguard_pgdata`) |
| **Qdrant Vector Database** | Qdrant Cloud or container (`qdrant/qdrant:v1.13.4`) | **1–2 vCPU, 1–2 GiB RAM** | Persistent volume (`roadguard_qdrant`, or embedded `data/knowledge/qdrant_db` for single-node) |

---

## 2. Environment Separation (`C47`)

Never bake `.env` secrets into images or commit `.env` to git:

- **Development (`.env.development.example`):** `ROADGUARD_ENV=development`, `ROADGUARD_AUTH_REQUIRED=false`, local SQLite fallback + embedded Qdrant, ephemeral CSPRNG JWT key if unset.
- **Testing (`.env.test.example`):** `ROADGUARD_ENV=test`, `ROADGUARD_AUTH_REQUIRED=true`, isolated per-test SQLite DB, zero live external network calls.
- **Production (`.env.production.example`):** `ROADGUARD_ENV=production`:
  - `ROADGUARD_AUTH_REQUIRED=true`
  - `ROADGUARD_ALLOW_SELF_REGISTRATION=false` (recommended)
  - `ROADGUARD_JWT_SECRET_KEY` (>= 32 chars mandatory at boot)
  - Explicit `ROADGUARD_CORS_ORIGINS` (wildcard `*` blocked by Pydantic startup check)
  - `ROADGUARD_STARTUP_STRICT_ARTIFACTS=true`
  - Valid `ROADGUARD_DATABASE_URL` (`postgresql+psycopg2://...`) and `GEMINI_API_KEY` (stored in host secret manager / untracked `.env`).

---

## 3. Operational Monitoring (`C49`)

- **Liveness & Dependency Readiness:** `GET /api/v1/health` (reports `group_a_ml_artifacts`, `knowledge_vector_db`, `llm_provider`, and `database` connectivity).
- **Performance & Error Telemetry:** `GET /api/v1/system/metrics` exposes uptime, `total_requests`, `requests_2xx`, `requests_4xx`, `requests_5xx`, `avg_latency_ms`, `max_latency_ms`, and per-route latency/error breakdowns. Every HTTP response emits `X-Process-Time-Ms` and `X-Request-ID`.
- **Log Hygiene:** `SecretSanitizingFilter` scrubs JWTs, database passwords, and API keys before writing structured JSON logs to stdout.

---

## 4. Deployment Validation Status on Current Host

- **Actual Status:** **Container definitions & environment templates implemented and validated by static/structural QA tests (`test_c45_c47_dockerfiles_compose_env_templates_and_gitignore`); live Docker container build/launch and remote cloud deployment are NOT executed because `docker` / `docker compose` CLI is not installed on this Windows host and cloud credentials are absent.**
- **Local Process Execution Verified:** Direct `uvicorn backend.app.main:app` + `npx next start` execution passed live E2E integration checks (`127.0.0.1`).
