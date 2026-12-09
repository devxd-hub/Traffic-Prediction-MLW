"""Reproducible CLI to migrate and ingest verified supplied datasets into ROADGUARD's database (Phase 4)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import get_settings, reset_settings_cache  # noqa: E402
from backend.app.database import DatabaseManager, reset_db_manager  # noqa: E402
from backend.app.services.ingestion import ingest_all_supplied_data  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Migrate and ingest supplied ROADGUARD datasets.")
    parser.add_argument("--database-url", default=None, help="Override ROADGUARD_DATABASE_URL.")
    parser.add_argument("--traffic-steps", type=int, default=48, help="Contiguous 5-min steps per sensor to ingest.")
    parser.add_argument("--anomaly-scan-steps", type=int, default=40, help="Held-out steps to scan for genuine anomalies.")
    parser.add_argument("--risk-samples", type=int, default=5, help="Cleaned test rows to evaluate & persist.")
    args = parser.parse_args()

    reset_settings_cache()
    reset_db_manager()
    settings = get_settings()
    db_url = args.database_url or settings.database_url

    alembic_cfg = AlembicConfig(str(PROJECT_ROOT / "backend" / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(PROJECT_ROOT / "backend" / "alembic"))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    alembic_command.upgrade(alembic_cfg, "head")

    mgr = DatabaseManager(database_url=db_url)
    try:
        with mgr.session_scope() as db:
            summary = ingest_all_supplied_data(
                db,
                traffic_steps_per_sensor=args.traffic_steps,
                anomaly_scan_steps=args.anomaly_scan_steps,
                risk_sample_count=args.risk_samples,
            )
    finally:
        mgr.dispose()

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
