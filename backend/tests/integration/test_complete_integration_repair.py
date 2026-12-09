"""Automated Integration Repair Verification Suite (Phases 2–7)."""

from __future__ import annotations

from pathlib import Path
import sys

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from fastapi.testclient import TestClient
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import Settings  # noqa: E402
from backend.app.database import DatabaseManager, reset_db_manager  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from backend.app.services.ingestion import (  # noqa: E402
    ingest_real_anomaly_detections,
    ingest_real_baseline_predictions,
    ingest_supplied_accident_records,
    ingest_traffic_test_windows,
    sync_knowledge_documents_ledger,
)


def _alembic_cfg(db_url: str) -> AlembicConfig:
    cfg = AlembicConfig(str(PROJECT_ROOT / "backend" / "alembic.ini"))
    cfg.set_main_option("script_location", str(PROJECT_ROOT / "backend" / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


@pytest.fixture()
def ingested_client(tmp_path: Path):
    """Isolated migrated SQLite DB populated from real supplied datasets (no synthetic data)."""
    reset_db_manager()
    db_file = tmp_path / "repaired_integration.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    alembic_command.upgrade(_alembic_cfg(db_url), "head")

    mgr = DatabaseManager(database_url=db_url)
    with mgr.session_scope() as db:
        t_res = ingest_traffic_test_windows(db, steps_per_sensor=6, datasets=("metr_la",))
        a_res = ingest_supplied_accident_records(db)
        anom_res = ingest_real_anomaly_detections(db, max_scan_steps=20)
        pred_res = ingest_real_baseline_predictions(db, risk_sample_count=2)
        kb_res = sync_knowledge_documents_ledger(db)
        assert t_res["total_inserted"] == 207 * 6
        assert a_res["total_inserted"] == 87
        assert anom_res["inserted"] >= 2
        assert pred_res["traffic_forecasts_inserted"] == 6
        assert pred_res["accident_risk_inserted"] == 2
        assert kb_res["total_docs"] == 37

    # Verify second run is 100% idempotent
    with mgr.session_scope() as db:
        assert ingest_traffic_test_windows(db, steps_per_sensor=6, datasets=("metr_la",))["total_inserted"] == 0
        assert ingest_supplied_accident_records(db)["total_inserted"] == 0
        assert ingest_real_anomaly_detections(db, max_scan_steps=20)["inserted"] == 0
        p2 = ingest_real_baseline_predictions(db, risk_sample_count=2)
        assert p2["traffic_forecasts_inserted"] == 0 and p2["accident_risk_inserted"] == 0
        assert sync_knowledge_documents_ledger(db)["inserted"] == 0
    mgr.dispose()

    settings = Settings(app_env="development", database_url=db_url)
    app_inst = create_app(settings=settings)
    with TestClient(app_inst) as client:
        yield client
    reset_db_manager()


def test_repaired_health_reports_seven_honest_components(ingested_client: TestClient) -> None:
    """Verify GET /api/v1/health reports app, ML, vector DB, RAG, LLM, DB & PostGIS status accurately."""
    r = ingested_client.get("/api/v1/health")
    assert r.status_code == 200
    data = r.json()["data"]
    assert data["overall_status"] == "HEALTHY"
    comp = {c["name"]: c for c in data["components"]}
    assert {
        "backend_app",
        "group_a_ml_artifacts",
        "knowledge_vector_db",
        "rag_pipeline",
        "llm_provider",
        "database",
        "postgis",
    } <= set(comp)
    assert comp["backend_app"]["status"] == "READY"
    assert comp["group_a_ml_artifacts"]["status"] == "READY"
    assert comp["knowledge_vector_db"]["status"] == "READY"
    assert comp["rag_pipeline"]["status"] == "READY"
    assert comp["database"]["status"] == "READY"
    assert comp["database"]["details"]["operational"] is True
    assert comp["database"]["details"]["table_counts"]["traffic_observations"] == 207 * 6
    assert comp["database"]["details"]["table_counts"]["accident_records"] == 87
    assert comp["postgis"]["status"] == "CONFIGURED_NOT_CONNECTED"


def test_repaired_sensors_window_samples_hotspots_and_kb_categories(ingested_client: TestClient) -> None:
    """Verify real sensor catalog, genuine 12-step windows, dataset risk rows, MoRTH centroids & KB filters."""
    # 1. Verified traffic sensors catalog
    r_sens = ingested_client.get("/api/v1/traffic/sensors", params={"dataset_id": "metr_la", "limit": 250})
    assert r_sens.status_code == 200
    sd = r_sens.json()["data"]
    assert sd["count"] == 207
    assert sd["geocoded_count"] == 0
    assert sd["sensors"][0]["road_id"] is None

    # 2. Real 12-step window from metr_la_test.npz
    r_win = ingested_client.get("/api/v1/traffic/window", params={"dataset_id": "metr_la", "sensor_id": "773869", "test_index": 0})
    assert r_win.status_code == 200
    wd = r_win.json()["data"]
    assert len(wd["steps"]) == 12
    assert wd["road_id"] is None
    assert "HELD_OUT_TEST_SPLIT" in wd["data_source"]

    # 3. Stored real telemetry & anomaly events
    r_hist = ingested_client.get("/api/v1/traffic/history", params={"dataset_id": "metr_la", "sensor_id": "773869", "limit": 10})
    assert r_hist.status_code == 200
    assert r_hist.json()["data"]["count"] == 6
    assert r_hist.json()["data"]["records"][0]["road_id"] is None

    r_anom = ingested_client.get("/api/v1/anomalies/events", params={"dataset_id": "metr_la", "limit": 20})
    assert r_anom.status_code == 200
    assert r_anom.json()["data"]["count"] >= 2
    assert all(ev["is_confirmed_incident"] is False for ev in r_anom.json()["data"]["events"])

    # 4. Real accident-risk samples + persisted Group A risk prediction
    r_samp = ingested_client.get("/api/v1/risk/samples", params={"limit": 5})
    assert r_samp.status_code == 200
    rs = r_samp.json()["data"]
    assert len(rs["samples"]) == 5
    assert rs["latest_prediction"] is not None
    assert "NOT_CALIBRATED" in rs["latest_prediction"]["calibration_status"]
    assert rs["latest_prediction"]["is_hypothetical"] is True

    # 5. India WGS84 bbox returns real MoRTH city/state centroids with road_id=None
    r_hs = ingested_client.get(
        "/api/v1/risk/hotspots",
        params={"min_lat": 8.0, "min_lon": 68.0, "max_lat": 35.0, "max_lon": 97.0, "include_city_aggregates": True},
    )
    assert r_hs.status_code == 200
    hs = r_hs.json()["data"]
    assert hs["total_road_hotspots"] == 0
    assert len(hs["nearby_recorded_accidents"]) >= 20
    assert all(acc["road_id"] is None for acc in hs["nearby_recorded_accidents"])

    # 6. Knowledge search works cleanly with BOTH canonical category & legacy alias
    for cat_val, expected_cat in (
        ("laws_and_regulations", "laws_and_regulations"),
        ("mv_act", "laws_and_regulations"),
    ):
        r_kb = ingested_client.post(
            "/api/v1/knowledge/search",
            json={"query": "speed limit penalty Motor Vehicles Act", "top_k": 3, "category": cat_val},
        )
        assert r_kb.status_code == 200
        kd = r_kb.json()["data"]
        assert kd["category_filter"] == expected_cat
        assert kd["total_hits"] >= 1
        assert all(h["category"] == expected_cat for h in kd["hits"])
