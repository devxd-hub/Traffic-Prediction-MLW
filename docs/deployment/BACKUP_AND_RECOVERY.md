# ROADGUARD — Backup & Recovery Procedures (`C50`)

## 1. Critical State Inventory

| Asset | Location | Backup Method | Frequency / Notes |
|---|---|---|---|
| **PostgreSQL + PostGIS Database** | `ROADGUARD_DATABASE_URL` | `pg_dump --format=custom` (or `sqlite3.Connection.backup` locally) via [`backup_roadguard.py`](file:///e:/PROJECTS/ROADGUARD-1/scripts/backup/backup_roadguard.py) | Daily / pre-migration; contains `users`, `revoked_tokens`, `predictions`, `explanations`, `anomaly_events`, `road_segments`, `traffic_observations`, `ai_conversations`, `tool_logs` |
| **Knowledge Docs & Embedded Qdrant** | `data/knowledge/` (or Qdrant snapshot API) | Timestamped `knowledge_store.zip` + SHA256 | Regenerable via `training/rag_ingest.py` & `training/rag_index_and_eval.py`, archived to avoid re-embedding wait |
| **ML Model Artifacts** | `models/` (`traffic/`, `accident_risk/`, `anomaly/`) | `models_sha256_manifest.json` integrity ledger + binary backup | Regenerable via `training/ml_runner.py` |
| **Application Config & Secrets** | `.env` (untracked) | Secure vault / password manager (**NEVER** stored inside code backups) | Managed separately outside git and backup zips |

## 2. CLI Commands (`scripts/backup/`)

### Create Verified Backup Bundle
- Linux/macOS: `./scripts/backup/backup_roadguard.sh --database-url "$ROADGUARD_DATABASE_URL"`
- Windows PowerShell: `.\scripts\backup\backup_roadguard.ps1 -ArgsList @("--database-url", "sqlite:///./roadguard_backend.db")`

### Verify Checksums & Restore to Isolated Target
- Linux/macOS: `./scripts/backup/restore_roadguard.sh --bundle-dir backups/roadguard_backup_<TS> --target-database-url "$TARGET_DB_URL"`
- Windows PowerShell: `.\scripts\backup\restore_roadguard.ps1 -ArgsList @("--bundle-dir", "backups\roadguard_backup_<TS>", "--target-database-url", "sqlite:///./restored.db")`

## 3. Automated Recovery Verification Evidence

`test_c50_database_and_artifact_backup_checksum_and_isolated_restore` in [`test_c45_c50_qa_deployment_recovery.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/tests/qa/test_c45_c50_qa_deployment_recovery.py) executed:
1. Live Alembic migration + `User` + `RoadSegment` + `TrafficObservation` insertion -> full backup bundle creation (`database.sqlite`, `knowledge_store.zip`, `models_sha256_manifest.json`, `backup_manifest.json`).
2. Isolated restore into a fresh database + fresh knowledge folder -> verified exact row parity (`60.5 mph`, `NH48_BAK_01`) and file parity.
3. Simulated byte tampering on `database.sqlite` -> verified SHA256 guard cleanly aborted restoration (`ValueError: Checksum mismatch`).
