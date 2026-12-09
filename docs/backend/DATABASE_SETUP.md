# ROADGUARD — Database & Alembic Setup Guide (`C5–C10`)

**Database Layer:** [`backend/app/database/`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/database/__init__.py) (`Base`, `build_engine`, `DatabaseManager`, `get_db`, `check_database_health`)  
**Alembic Configuration:** [`backend/alembic.ini`](file:///e:/PROJECTS/ROADGUARD-1/backend/alembic.ini), [`backend/alembic/env.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/alembic/env.py)  
**Test Suite:** [`backend/tests/database/test_c5_c10_database_geospatial.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/tests/database/test_c5_c10_database_geospatial.py)

---

## 1. Current Environment Status (Honest Audit)
- **Installed & Verified Runtime Libraries:** `sqlalchemy 2.0.52`, `alembic 1.19.1`, `psycopg2-binary 2.9.11` (`geoalchemy2`, `shapely`, `pyproj` are `NOT_INSTALLED`).
- **Host PostgreSQL Server:** `postgresql-x64-18` is running on `127.0.0.1:5432` (`pg_isready` passing), **however** `C:\Program Files\PostgreSQL\18\share\extension` contains **zero `*postgis*` files** and no database username/password exists in `.env`.
- **Verified Scope:** Full Alembic `upgrade` / `downgrade` / `re-upgrade`, all `14` ORM tables/FKs/constraints/rollbacks, and SRID `4326` geospatial queries were executed against an **isolated SQLite test database**, plus **offline PostgreSQL SQL DDL generation** verifying `CREATE EXTENSION IF NOT EXISTS postgis`, `geometry(LineString, 4326)`, `geography(Point, 4326)`, and `USING GIST` index creation.

---

## 2. Production / Development PostgreSQL + PostGIS Setup Instructions

1. **Install PostGIS for PostgreSQL 18** (via EnterpriseDB Stack Builder -> *Spatial Extensions -> PostGIS* on Windows, or `apt install postgresql-18-postgis-3` / Docker `postgis/postgis:17-3.4`).
2. **Create Database & Enable PostGIS:**
   ```sql
   CREATE USER roadguard_user WITH PASSWORD 'change_me';
   CREATE DATABASE roadguard OWNER roadguard_user;
   \c roadguard
   CREATE EXTENSION IF NOT EXISTS postgis;
   ```
3. **Configure `.env` (from [`.env.example`](file:///e:/PROJECTS/ROADGUARD-1/.env.example)):**
   ```ini
   ROADGUARD_DATABASE_URL=postgresql+psycopg2://roadguard_user:change_me@localhost:5432/roadguard
   ```

---

## 3. Alembic Migration Workflow (`C8`)

Never hand-create or drop tables in production. Always manage schema evolution through Alembic:
- **Inspect generated SQL (safe dry-run):**
  ```powershell
  python -B -m alembic -c backend/alembic.ini upgrade head --sql
  ```
- **Apply migrations:**
  ```powershell
  python -B -m alembic -c backend/alembic.ini upgrade head
  ```
- **Rollback one revision or full base:**
  ```powershell
  python -B -m alembic -c backend/alembic.ini downgrade -1
  python -B -m alembic -c backend/alembic.ini downgrade base
  ```
- **Create a new schema migration after editing models:**
  ```powershell
  python -B -m alembic -c backend/alembic.ini revision --autogenerate -m "describe_change"
  ```

---

## 4. Connection Pooling & Transaction Management (`C9`)
- [`DatabaseManager`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/database/session.py) configures PostgreSQL pooling (`pool_size=5`, `max_overflow=10`, `pool_timeout=15`, `pool_recycle=1800`, `pool_pre_ping=True`, `connect_timeout=5`), and SQLite foreign-key enforcement (`PRAGMA foreign_keys=ON;`).
- FastAPI endpoints inject sessions via `Depends(get_db)` (`dependency_session()` commits clean transactions, rolls back exceptions automatically, and closes connections cleanly).
- Non-HTTP background/CLI jobs use `with get_db_manager().session_scope() as db:`.
