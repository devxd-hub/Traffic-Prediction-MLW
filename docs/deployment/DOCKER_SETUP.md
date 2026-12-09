# ROADGUARD — Docker & Service Orchestration Setup (`C45–C46`)

## 1. Container Definitions

- **Backend ([`backend/Dockerfile`](file:///e:/PROJECTS/ROADGUARD-1/backend/Dockerfile)):** Python 3.13-slim image running as non-root `roadguard` user, installing dependencies from `pyproject.toml`, running `alembic -c backend/alembic.ini upgrade head` cleanly before `uvicorn backend.app.main:app --host 0.0.0.0 --port 8000`, with HTTP `HEALTHCHECK` on `/api/v1/health`.
- **Frontend ([`frontend/Dockerfile`](file:///e:/PROJECTS/ROADGUARD-1/frontend/Dockerfile)):** Multi-stage Node 22-alpine non-root image compiling via `npx next build --webpack` and serving on port `3000`.
- **Orchestration ([`docker-compose.yml`](file:///e:/PROJECTS/ROADGUARD-1/docker-compose.yml)):** Orchestrates `postgres` (`postgis/postgis:17-3.5-alpine`), `qdrant` (`qdrant/qdrant:v1.13.4`), `backend`, and `frontend` with:
  - Ordered startup: `backend` depends on `postgres` (`condition: service_healthy`) & `qdrant`; `frontend` depends on `backend` (`condition: service_healthy`).
  - Persistent named volumes: `roadguard_pgdata` (`/var/lib/postgresql/data`) and `roadguard_qdrant` (`/qdrant/storage`), plus bind mounts for `./models`, `./datasets/processed`, and `./data/knowledge`.
  - Restart policies (`restart: unless-stopped`) and `.dockerignore` excluding `.env`, caches, `.venv`, raw datasets, and SQLite scratch DBs.

## 2. Running With Docker Compose (Target Host With Docker Engine)

```bash
# 1. Create untracked .env from production or development profile and set strong secrets
cp .env.production.example .env

# 2. Build and start services in dependency order
docker compose up -d --build

# 3. Inspect service health & logs
docker compose ps
docker compose logs -f backend
```

## 3. Host Constraint Note

On this Windows development workstation (`2026-12-09`), `docker` and `docker compose` are **not installed**; therefore, container builds and `docker compose up` have not been executed locally on this host. Configuration syntax, non-root users, healthchecks, volumes, and secret exclusions were checked by [`test_c45_c50_qa_deployment_recovery.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/tests/qa/test_c45_c50_qa_deployment_recovery.py).
