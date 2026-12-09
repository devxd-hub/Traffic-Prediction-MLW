"""QA Verification Tests for Deployment Artifacts, Env Separation, Monitoring & Recovery (C45–C50)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from fastapi.testclient import TestClient
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import Settings, reset_settings_cache  # noqa: E402
from backend.app.database import DatabaseManager, reset_db_manager  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from backend.app.models import RoadSegment  # noqa: E402
from backend.app.services.auth import create_user_account  # noqa: E402
from backend.app.services.traffic import TrafficObservationInput, query_traffic_observations, save_traffic_observations  # noqa: E402
from scripts.backup.backup_roadguard import create_backup_bundle, restore_backup_bundle  # noqa: E402


def _make_alembic_cfg(db_url: str) -> AlembicConfig:
    cfg = AlembicConfig(str(PROJECT_ROOT / "backend" / "alembic.ini"))
    cfg.set_main_option("script_location", str(PROJECT_ROOT / "backend" / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


def test_c45_c47_dockerfiles_compose_env_templates_and_gitignore() -> None:
    """Verify Dockerfiles, docker-compose.yml, env separation templates & .gitignore secret safety."""
    be_df = (PROJECT_ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")
    fe_df = (PROJECT_ROOT / "frontend" / "Dockerfile").read_text(encoding="utf-8")
    dc_yml = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    gi = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")

    assert "USER roadguard" in be_df and "HEALTHCHECK" in be_df and "alembic" in be_df
    assert "USER nextjs" in fe_df and "next build --webpack" in fe_df
    assert "postgis/postgis" in dc_yml and "qdrant/qdrant" in dc_yml
    assert "roadguard_pgdata:" in dc_yml and "roadguard_qdrant:" in dc_yml
    assert "service_healthy" in dc_yml
    assert ".env" in gi and "backups/" in gi

    # Optional PyYAML structural check when installed
    try:
        import yaml  # type: ignore[import-untyped]

        parsed = yaml.safe_load(dc_yml)
        assert set(parsed["services"].keys()) == {"postgres", "qdrant", "backend", "frontend"}
    except ImportError:
        assert "backend:" in dc_yml and "frontend:" in dc_yml

    for env_name in (".env.example", ".env.development.example", ".env.test.example", ".env.production.example"):
        p = PROJECT_ROOT / env_name
        assert p.exists(), f"Missing {env_name}"
        content = p.read_text(encoding="utf-8")
        assert "AIzaSy" not in content

    fe_env = (PROJECT_ROOT / "frontend" / ".env.example").read_text(encoding="utf-8")
    assert "NEXT_PUBLIC_API_BASE_URL" in fe_env
    assert "JWT_SECRET" not in fe_env and "GEMINI_API_KEY" not in fe_env


def test_c49_operational_monitoring_metrics_and_process_time_header(tmp_path: Path) -> None:
    """Verify /api/v1/system/metrics accurately tracks request counts, 4xx/5xx, latency & zero secrets."""
    reset_db_manager()
    reset_settings_cache()
    settings = Settings(
        app_env="test",
        database_url=f"sqlite:///{(tmp_path / 'mon.db').as_posix()}",
        gemini_api_key="AIzaSyFakeMonitorSecret987654321",
        jwt_secret_key="monitoring-test-secret-at-least-32chars!!",
    )
    app_inst = create_app(settings=settings)
    with TestClient(app_inst) as client:
        r_ok = client.get("/api/v1/health")
        assert r_ok.status_code == 200
        assert float(r_ok.headers["X-Process-Time-Ms"]) >= 0.0

        # Trigger one 404 to verify error_4xx counter
        assert client.get("/api/v1/nonexistent_route").status_code == 404

        r_met = client.get("/api/v1/system/metrics")
        assert r_met.status_code == 200
        m = r_met.json()["data"]
        assert m["total_requests"] >= 2
        assert m["requests_2xx"] >= 1
        assert m["requests_4xx"] >= 1
        assert m["avg_latency_ms"] >= 0.0
        assert "GET /api/v1/health" in m["routes"]
        assert "AIzaSyFakeMonitorSecret" not in r_met.text
        assert "monitoring-test-secret" not in r_met.text
    reset_db_manager()
    reset_settings_cache()


def test_c50_database_and_artifact_backup_checksum_and_isolated_restore(tmp_path: Path) -> None:
    """Verify backup bundle creation, SHA256 tamper rejection, and isolated restore row parity."""
    reset_db_manager()
    src_db = tmp_path / "source.db"
    src_url = f"sqlite:///{src_db.as_posix()}"
    alembic_command.upgrade(_make_alembic_cfg(src_url), "head")

    mgr = DatabaseManager(database_url=src_url)
    with mgr.session_scope() as db:
        create_user_account(
            db,
            email="backup.verify@roadguard.local",
            full_name="Backup Tester",
            password="BackupTest!2026",
            role="user",
        )
        db.add(
            RoadSegment(
                road_id="NH48_BAK_01",
                region_name="Delhi",
                road_name="NH-48 Backup Segment",
                highway_class="trunk",
                speed_limit_kph=100.0,
                srid=4326,
                centroid_lat=28.5450,
                centroid_lon=77.1200,
                min_lat=28.5400,
                min_lon=77.1100,
                max_lat=28.5500,
                max_lon=77.1300,
                geometry_wkt="LINESTRING (77.1100 28.5400, 77.1300 28.5500)",
            )
        )
        db.flush()
        save_traffic_observations(
            db,
            [
                TrafficObservationInput(
                    dataset_id="metr_la",
                    sensor_id="773869",
                    observed_at_utc=datetime(2026, 12, 9, 6, 0, tzinfo=timezone.utc),
                    traffic_speed_mph=60.5,
                    road_id="NH48_BAK_01",
                )
            ],
        )
    mgr.dispose()

    fake_kb = tmp_path / "kb"
    fake_kb.mkdir()
    (fake_kb / "sample_doc.txt").write_text("MV Act Section 112 speed compliance", encoding="utf-8")
    fake_models = tmp_path / "models"
    fake_models.mkdir()
    (fake_models / "dummy.json").write_text('{"version":"1.0"}', encoding="utf-8")

    bundle = create_backup_bundle(
        database_url=src_url,
        backup_root=tmp_path / "backups",
        knowledge_dir=fake_kb,
        models_dir=fake_models,
        include_artifacts=True,
    )
    bundle_dir = Path(bundle["bundle_dir"])
    assert (bundle_dir / "database.sqlite").exists()
    assert (bundle_dir / "knowledge_store.zip").exists()
    assert (bundle_dir / "models_sha256_manifest.json").exists()

    # Isolated restore into fresh database + knowledge directory
    dst_db = tmp_path / "restored.db"
    dst_url = f"sqlite:///{dst_db.as_posix()}"
    dst_kb = tmp_path / "restored_kb"
    res = restore_backup_bundle(bundle_dir=bundle_dir, target_database_url=dst_url, target_knowledge_dir=dst_kb)
    assert res["status"] == "RESTORED"
    assert (dst_kb / "sample_doc.txt").read_text(encoding="utf-8") == "MV Act Section 112 speed compliance"

    mgr2 = DatabaseManager(database_url=dst_url)
    try:
        with mgr2.session_scope() as db:
            rows = query_traffic_observations(db, road_id="NH48_BAK_01")
            assert len(rows) == 1
            assert rows[0]["traffic_speed_mph"] == pytest.approx(60.5)
    finally:
        mgr2.dispose()

    # Verify SHA256 corruption detection blocks restore
    (bundle_dir / "database.sqlite").write_bytes(b"corrupted-bytes")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        restore_backup_bundle(bundle_dir=bundle_dir, target_database_url=dst_url)
    reset_db_manager()
