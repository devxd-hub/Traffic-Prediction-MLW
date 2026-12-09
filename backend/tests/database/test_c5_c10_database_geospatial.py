"""Tests for ROADGUARD Milestone C.2 Database, Migrations, Pooling & Geospatial Queries (C5–C10)."""

from __future__ import annotations

from datetime import datetime, timezone
import io
from pathlib import Path
import sys

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.database import DatabaseManager  # noqa: E402
from backend.app.models import (  # noqa: E402
    AIConversation,
    AIMessage,
    AccidentRecord,
    AnomalyEvent,
    Explanation,
    KnowledgeDocument,
    ModelVersion,
    Prediction,
    RoadConnection,
    RoadSegment,
    ToolLog,
    TrafficObservation,
    User,
)
from backend.app.services.geo.spatial import (  # noqa: E402
    InvalidCoordinateError,
    RoadMatchingPolicy,
    SRID_WGS84,
    associate_observation_to_road,
    find_nearby_accidents,
    find_nearby_road_segments,
    find_roads_in_bbox,
)

EXPECTED_TABLES = {
    "users",
    "revoked_tokens",
    "road_segments",
    "road_connections",
    "traffic_observations",
    "weather_observations",
    "accident_records",
    "model_versions",
    "predictions",
    "anomaly_events",
    "explanations",
    "knowledge_documents",
    "ai_conversations",
    "ai_messages",
    "tool_logs",
}


def _make_alembic_cfg(db_url: str, output_buf: io.StringIO | None = None) -> AlembicConfig:
    cfg = AlembicConfig(str(PROJECT_ROOT / "backend" / "alembic.ini"), stdout=output_buf or sys.stdout)
    cfg.set_main_option("script_location", str(PROJECT_ROOT / "backend" / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


# ==============================================================================
# 1. C8 — ALEMBIC MIGRATION UPGRADE, DOWNGRADE & POSTGRES POSTGIS OFFLINE DDL
# ==============================================================================


def test_alembic_upgrade_downgrade_and_postgresql_postgis_sql(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify full Alembic upgrade -> 14 tables -> clean downgrade -> re-upgrade + Postgres PostGIS SQL."""
    db_file = tmp_path / "migration_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    cfg = _make_alembic_cfg(db_url)

    # 1. Upgrade to head
    alembic_command.upgrade(cfg, "head")
    mgr = DatabaseManager(database_url=db_url)
    try:
        health = mgr.check_health()
        assert health["connected"] is True and health["dialect"] == "sqlite"
        tables = set(inspect(mgr.engine).get_table_names()) - {"alembic_version"}
        assert tables == EXPECTED_TABLES
    finally:
        mgr.dispose()

    # 2. Downgrade cleanly to base
    alembic_command.downgrade(cfg, "base")
    mgr2 = DatabaseManager(database_url=db_url)
    try:
        tables_after_down = set(inspect(mgr2.engine).get_table_names()) - {"alembic_version"}
        assert tables_after_down == set()
    finally:
        mgr2.dispose()

    # 3. Re-upgrade cleanly
    alembic_command.upgrade(cfg, "head")
    mgr3 = DatabaseManager(database_url=db_url)
    try:
        assert (set(inspect(mgr3.engine).get_table_names()) - {"alembic_version"}) == EXPECTED_TABLES
    finally:
        mgr3.dispose()

    # 4. Generate offline PostgreSQL SQL script verifying PostGIS SRID 4326 + GiST DDL emissions
    _ = capsys.readouterr()
    pg_cfg = _make_alembic_cfg("postgresql+psycopg2://rg:pw@localhost:5432/roadguard")
    alembic_command.upgrade(pg_cfg, "head", sql=True)
    sql_txt = capsys.readouterr().out
    assert "CREATE EXTENSION IF NOT EXISTS postgis" in sql_txt
    assert "geometry(LineString, 4326)" in sql_txt
    assert "USING GIST (geom)" in sql_txt
    assert "geography(Point, 4326)" in sql_txt


# ==============================================================================
# 2. C5, C7, C9 — CONSTRAINTS, RELATIONSHIPS, ROLLBACK & DB UNAVAILABLE
# ==============================================================================


def test_schema_constraints_relationships_rollback_and_unavailable_db(tmp_path: Path) -> None:
    """Verify ORM FKs, uniqueness, check constraints, nullable road_id, rollback & unreachable DB safety."""
    # Unreachable PostgreSQL instance fails gracefully without exposing secret password
    bad_mgr = DatabaseManager(database_url="postgresql+psycopg2://rg:SecretPassword99@127.0.0.1:59999/missing")
    try:
        h = bad_mgr.check_health()
        assert h["connected"] is False
        assert h["dialect"] == "postgresql"
        assert "SecretPassword99" not in str(h)
    finally:
        bad_mgr.dispose()

    db_url = f"sqlite:///{(tmp_path / 'schema_test.db').as_posix()}"
    alembic_command.upgrade(_make_alembic_cfg(db_url), "head")
    mgr = DatabaseManager(database_url=db_url)
    try:
        now = datetime.now(timezone.utc)
        # Valid relational insert preserving nullable road_id on Group A telemetry/predictions
        with mgr.session_scope() as s:
            u = User(user_id="u1", email="analyst@roadguard.in", full_name="Ravi Kumar", role="analyst", hashed_password="hash")
            r1 = RoadSegment(
                road_id="IND-BLR-001",
                region_name="Bengaluru",
                road_name="MG Road",
                highway_class="primary",
                srid=4326,
                geometry_wkt="LINESTRING (77.6000 12.9750, 77.6100 12.9750)",
                centroid_lat=12.9750,
                centroid_lon=77.6050,
                min_lat=12.9750,
                min_lon=77.6000,
                max_lat=12.9750,
                max_lon=77.6100,
            )
            r2 = RoadSegment(
                road_id="IND-BLR-002",
                region_name="Bengaluru",
                road_name="Brigade Road",
                highway_class="secondary",
                srid=4326,
                geometry_wkt="LINESTRING (77.6070 12.9710, 77.6070 12.9750)",
                centroid_lat=12.9730,
                centroid_lon=77.6070,
                min_lat=12.9710,
                min_lon=77.6070,
                max_lat=12.9750,
                max_lon=77.6070,
            )
            mv = ModelVersion(
                model_name="XGBoost",
                model_version="xgboost-3.4.1-metr_la-15min",
                model_family="gradient_boosting",
                task_type="traffic_forecasting",
                calibration_status="N/A",
            )
            s.add_all([u, r1, r2, mv])
            s.flush()

            s.add(RoadConnection(source_road_id="IND-BLR-001", target_road_id="IND-BLR-002", distance_m=220.0))
            s.add(TrafficObservation(dataset_id="metr_la", sensor_id="773869", road_id=None, observed_at_utc=now, traffic_speed_mph=61.4))
            pred = Prediction(
                prediction_id="pred-001",
                model_version_id=mv.model_version_id,
                road_id=None,
                dataset_id="metr_la",
                sensor_id="773869",
                domain="traffic_forecasting",
                prediction_timestamp_utc=now,
                predicted_value=60.8,
                target_unit="mph",
                calibration_status="N/A",
                is_hypothetical=False,
            )
            anom = AnomalyEvent(
                event_id="anom-001",
                model_version_id=mv.model_version_id,
                road_id=None,
                dataset_id="metr_la",
                sensor_id="773869",
                event_timestamp_utc=now,
                anomaly_score=0.71,
                detection_threshold=0.62,
                detection_status="STATISTICAL_ANOMALY",
            )
            s.add_all([pred, anom])
            s.flush()

            s.add(Explanation(explanation_id="exp-001", prediction_id="pred-001", method="TreeSHAP", feature_attributions_json={"lag_1": 0.4}, is_causal=False))
            s.add(KnowledgeDocument(doc_id="mv_act_1988", title="MV Act 1988", source="India Code", category="laws_and_regulations", source_authority="HIGH", file_path="raw/mv.pdf", sha256="abc123", total_pages=111, chunk_count=300))
            conv = AIConversation(conversation_id="sess-001", user_id="u1", last_intent="traffic_prediction")
            s.add(conv)
            s.flush()
            msg = AIMessage(conversation_id="sess-001", role="assistant", content="Forecast 60.8 mph [1].", validation_status="OK")
            s.add(msg)
            s.flush()
            s.add(ToolLog(conversation_id="sess-001", message_id=msg.message_id, tool_name="get_traffic_forecast", arguments_json={"sensor_id": "773869"}, execution_status="OK", latency_ms=12.4))

        # Transaction rollback verification: forced error inside session_scope rolls back user insert completely
        with pytest.raises(RuntimeError, match="abort_tx"):
            with mgr.session_scope() as s:
                s.add(User(user_id="u_rollback", email="rollback@roadguard.in", full_name="Temp", hashed_password="x"))
                s.flush()
                raise RuntimeError("abort_tx")

        with mgr.session_scope() as s:
            assert s.get(User, "u_rollback") is None

        # Constraint enforcement: duplicate email, self-loop road connection & invalid latitude > 90 rejected
        with pytest.raises(IntegrityError):
            with mgr.session_scope() as s:
                s.add(User(user_id="u2", email="analyst@roadguard.in", full_name="Dup", hashed_password="x"))
        with pytest.raises(IntegrityError):
            with mgr.session_scope() as s:
                s.add(RoadConnection(source_road_id="IND-BLR-001", target_road_id="IND-BLR-001", distance_m=0.0))
        with pytest.raises(IntegrityError):
            with mgr.session_scope() as s:
                s.add(
                    RoadSegment(
                        road_id="BAD-LAT",
                        region_name="X",
                        srid=4326,
                        geometry_wkt="LINESTRING (77.6 12.9, 77.7 12.9)",
                        centroid_lat=95.0,
                        centroid_lon=77.6,
                        min_lat=12.9,
                        min_lon=77.6,
                        max_lat=12.9,
                        max_lon=77.7,
                    )
                )
    finally:
        mgr.dispose()


# ==============================================================================
# 3. C6, C10 — GEOSPATIAL QUERIES, POLICY MATCHING & INVALID COORDINATES
# ==============================================================================


def test_geospatial_queries_matching_policy_and_invalid_coordinates(tmp_path: Path) -> None:
    """Verify SRID 4326 nearby roads, bbox filter, strict snap/ambiguity policy, nearby accidents & bounds."""
    db_url = f"sqlite:///{(tmp_path / 'geo_test.db').as_posix()}"
    alembic_command.upgrade(_make_alembic_cfg(db_url), "head")
    mgr = DatabaseManager(database_url=db_url)
    try:
        with mgr.session_scope() as s:
            # Road A: east-west at lat=12.97500, lon=[77.600, 77.610]
            s.add(
                RoadSegment(
                    road_id="ROAD-MAIN",
                    region_name="Bengaluru",
                    road_name="Corridor A",
                    highway_class="primary",
                    srid=SRID_WGS84,
                    geometry_wkt="LINESTRING (77.6000 12.9750, 77.6100 12.9750)",
                    centroid_lat=12.9750,
                    centroid_lon=77.6050,
                    min_lat=12.9750,
                    min_lon=77.6000,
                    max_lat=12.9750,
                    max_lon=77.6100,
                )
            )
            # Road B: closely parallel service lane ~11m north at lat=12.97510
            s.add(
                RoadSegment(
                    road_id="ROAD-PARALLEL",
                    region_name="Bengaluru",
                    road_name="Parallel Service",
                    highway_class="residential",
                    srid=SRID_WGS84,
                    geometry_wkt="LINESTRING (77.6000 12.9751, 77.6100 12.9751)",
                    centroid_lat=12.9751,
                    centroid_lon=77.6050,
                    min_lat=12.9751,
                    min_lon=77.6000,
                    max_lat=12.9751,
                    max_lon=77.6100,
                )
            )
            # Road C: ~800m south
            s.add(
                RoadSegment(
                    road_id="ROAD-SOUTH",
                    region_name="Bengaluru",
                    road_name="Outer Link",
                    highway_class="secondary",
                    srid=SRID_WGS84,
                    geometry_wkt="LINESTRING (77.6000 12.9680, 77.6100 12.9680)",
                    centroid_lat=12.9680,
                    centroid_lon=77.6050,
                    min_lat=12.9680,
                    min_lon=77.6000,
                    max_lat=12.9680,
                    max_lon=77.6100,
                )
            )
            # Accident records: 1 close geocoded, 1 distant geocoded, 1 non-geocoded macro row
            s.add_all([
                AccidentRecord(source_record_key="ACC-NEAR", source_dataset="geo_sample", city_or_state="Bengaluru", report_year=2024, road_id="ROAD-MAIN", severity_label="Moderate", fatalities_count=1, latitude=12.9749, longitude=77.6050),
                AccidentRecord(source_record_key="ACC-FAR", source_dataset="geo_sample", city_or_state="Bengaluru", report_year=2024, road_id="ROAD-SOUTH", severity_label="Low", fatalities_count=0, latitude=12.9680, longitude=77.6050),
                AccidentRecord(source_record_key="ACC-NOGPS", source_dataset="morth_2024", city_or_state="Delhi", report_year=2024, road_id=None, accidents_count=5800),
            ])

        with mgr.session_scope() as s:
            # 1. Nearby radius query excludes ROAD-SOUTH (>800m) when radius_m=300
            hits = find_nearby_road_segments(s, latitude=12.9748, longitude=77.6050, radius_m=300.0)
            assert [h.road_id for h in hits] == ["ROAD-MAIN", "ROAD-PARALLEL"]

            # 2. Bounding-box retrieval filters cleanly by region & highway_class
            bbox_hits = find_roads_in_bbox(s, min_lat=12.9670, min_lon=77.5990, max_lat=12.9760, max_lon=77.6110, highway_class="secondary")
            assert [h.road_id for h in bbox_hits] == ["ROAD-SOUTH"]

            # 3. Clean snap: south of ROAD-MAIN by ~22m -> ~22m from MAIN vs ~33m from PARALLEL (11m separation >= 10m)
            snap_ok = associate_observation_to_road(s, latitude=12.9748, longitude=77.6050, policy=RoadMatchingPolicy(max_snap_distance_m=50.0, min_separation_margin_m=10.0))
            assert snap_ok.status == "ASSOCIATED" and snap_ok.matched_road_id == "ROAD-MAIN"

            # 4. Ambiguous intersection tie directly midway (12.97505) -> both roads ~5.5m away -> rejected cleanly!
            snap_tie = associate_observation_to_road(s, latitude=12.97505, longitude=77.6050, policy=RoadMatchingPolicy(max_snap_distance_m=50.0, min_separation_margin_m=10.0))
            assert snap_tie.status == "AMBIGUOUS_TIE_REJECTED" and snap_tie.matched_road_id is None

            # 5. Moderate-far point ~100m away (> max_snap_distance_m=50m, within search radius=150m) -> TOO_FAR_UNMAPPED
            snap_far = associate_observation_to_road(s, latitude=12.9741, longitude=77.6050, policy=RoadMatchingPolicy(max_snap_distance_m=50.0))
            assert snap_far.status == "TOO_FAR_UNMAPPED" and snap_far.matched_road_id is None

            # Very distant point ~445m away -> NO_ROADS_IN_RANGE
            snap_none = associate_observation_to_road(s, latitude=12.9710, longitude=77.6050, policy=RoadMatchingPolicy(max_snap_distance_m=50.0))
            assert snap_none.status == "NO_ROADS_IN_RANGE" and snap_none.matched_road_id is None

            # 6. Nearby accidents excludes un-geocoded MoRTH rows and far accidents
            acc_hits = find_nearby_accidents(s, latitude=12.9750, longitude=77.6050, radius_m=300.0)
            assert len(acc_hits) == 1 and acc_hits[0]["source_record_key"] == "ACC-NEAR"

            # 7. Invalid coordinates rejected strictly
            with pytest.raises(InvalidCoordinateError):
                find_nearby_road_segments(s, latitude=91.0, longitude=77.6)
            with pytest.raises(InvalidCoordinateError):
                find_nearby_road_segments(s, latitude=12.9, longitude=181.0)
            with pytest.raises(InvalidCoordinateError):
                find_nearby_road_segments(s, latitude=float("nan"), longitude=77.6)
            with pytest.raises(InvalidCoordinateError):
                find_roads_in_bbox(s, min_lat=13.0, min_lon=77.0, max_lat=12.0, max_lon=78.0)
    finally:
        mgr.dispose()
