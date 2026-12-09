# ROADGUARD — Group C & Full-System Test Report (`C51–C56`)

## 1. Test Environment & Scope

- **Host OS:** Windows (`Python 3.13.7`, `pytest 9.1.1`, `Node v22.22.2`, `Next.js 16.4.6`).
- **Database Execution Context:** Isolated per-test SQLite databases migrated cleanly via Alembic `20261208_0001 -> 20261208_0002 -> 20261209_0003` (`PRAGMA foreign_keys = ON`) plus offline PostgreSQL/PostGIS SQL DDL emission (`alembic upgrade head --sql`). Live PostgreSQL/PostGIS host execution remains unconfigured on this workstation (`C5–C6` `PARTIAL`).
- **Docker CLI Context:** `docker` / `docker compose` are absent on this host; Dockerfiles, `.dockerignore`, and `docker-compose.yml` underwent static/structural QA checks (`C45–C46` `PARTIAL`).

---

## 2. Executed Suites & Observed Results

| Category (`C51–C56`) | Command Executed | Execution Mode | Passed | Failed | Skipped | Duration |
|---|---|---|---|---|---|---|
| **C51–C52–C56** (`qa`, `security`, `api`, `integration`) | `python -B -m pytest -p no:cacheprovider backend\tests\qa\ backend\tests\security\ backend\tests\api\ backend\tests\integration\ -v` | `BypassSandbox: true` (Windows AnyIO socketpair) | **19** | **0** | **0** | 28.46s |
| **C53** Database & Geospatial (`database`) | `python -B -m pytest -p no:cacheprovider backend\tests\database\ -v` | Sandboxed (`BypassSandbox: false`) | **9** | **0** | **0** | 15.21s |
| **C54** Group A ML & Data (`traffic`, `accident_risk`, `anomaly`, `explainability`, `evaluation`, `preprocessing`, `registry`) | `python -B -m pytest -p no:cacheprovider backend\tests\traffic\ backend\tests\accident_risk\ backend\tests\anomaly\ backend\tests\explainability\ backend\tests\evaluation\ backend\tests\preprocessing\ backend\tests\registry\ -q` | Sandboxed (`BypassSandbox: false`) | **168** | **0** | **0** | 179.55s |
| **C55** Group B RAG, LLM, Orchestration, Scenarios & Reports | `python -B -m pytest -p no:cacheprovider backend\tests\rag\ backend\tests\llm\ backend\tests\intelligence\ backend\tests\scenarios\ backend\tests\reports\ -v` | `BypassSandbox: true` (needed for 5 live Gemini tests; sandboxed run had `49 passed, 5 failed` on network calls) | **54** | **0** | **0** | 75.39s |
| **Frontend Static & Type Checks** | `npx tsc --noEmit` & `npm run lint` | Sandboxed | **Pass (0 err)** | **0** | — | 21s |
| **Frontend Production Build** | `npx next build --webpack` | `BypassSandbox: true` (default Turbopack hits Windows `@tailwindcss/turbopack` IPC panic) | **Pass (8/8 routes)** | **0** | — | ~44s |
| **Total Backend (`pytest`)** | All Python test suites above | Mixed | **250** | **0** | **0** | ~299s |

---

## 3. Failures & Environmental Observations During Verification

1. **Sandboxed Live Gemini Calls (Environmental):** Running Group B inside the network-blocked sandbox failed all `5` live Gemini smoke/E2E tests with `PROVIDER_ERROR`; re-running with outbound network (`BypassSandbox: true`) passed all **`54/54`** tests using the live configured `GEMINI_API_KEY`.
2. **Next.js Turbopack CSS Loader Panic on Windows:** Pre-existing [`frontend/next.config.ts`](file:///e:/PROJECTS/ROADGUARD-1/frontend/next.config.ts) specifies `@tailwindcss/turbopack@4.3.3`; stock `next build` panics in child Node loader IPC on Windows, whereas `npx next build --webpack` compiles and prerenders all `8/8` targets cleanly.
3. **Non-Blocking Deprecation/Syntax Warnings:** Pre-existing warnings remain in third-party `keras`/`sklearn`/`starlette.testclient` and Group A `a4_cleaning.py` / `a5_normalization.py` (`datetime.utcnow()`) / `a7_geospatial.py` docstring `\e`. Zero test failures or relaxed assertions occurred.
