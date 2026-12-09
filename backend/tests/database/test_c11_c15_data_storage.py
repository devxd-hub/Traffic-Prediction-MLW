"""Tests for ROADGUARD Milestone C.3 Data Storage & Service Layer (C11–C15)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import io
from pathlib import Path
import sys

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
import pytest
from sqlalchemy import inspect

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.database import DatabaseManager  # noqa: E402
from backend.app.explainability import RoadguardExplainer, standardize_explanation  # noqa: E402
from backend.app.llm.tools import execute_validated_tool  # noqa: E402
from backend.app.ml.anomaly import build_anomaly_event  # noqa: E402
from backend.app.models import RoadSegment  # noqa: E402
from backend.app.services._storage_utils import StorageValidationError  # noqa: E402
from backend.app.services.accidents import (  # noqa: E402
    AccidentRecordInput,
    ingest_morth_city_risk_csv,
    query_accident_records,
    save_accident_records,
)
from backend.app.services.anomalies import query_anomaly_events, save_anomaly_event  # noqa: E402
from backend.app.services.explanations import query_explanations, save_explanation  # noqa: E402
from backend.app.services.predictions import (  # noqa: E402
    get_prediction_with_explanations,
    query_predictions,
    save_accident_risk_prediction,
    save_traffic_forecast_prediction,
)
from backend.app.services.traffic import (  # noqa: E402
    TrafficObservationInput,
    query_traffic_observations,
    save_traffic_observations,
)
from backend.app.services.weather import (  # noqa: E402
    WeatherObservationInput,
    get_weather_coverage_status,
    query_weather_observations,
    save_weather_observation,
)


def _make_alembic_cfg(db_url: str, output_buf: io.StringIO | None = None) -> AlembicConfig:
    cfg = AlembicConfig(str(PROJECT_ROOT / "backend" / "alembic.ini"), stdout=output_buf or sys.stdout)
    cfg.set_main_option("script_location", str(PROJECT_ROOT / "backend" / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


@pytest.fixture()
def isolated_db(tmp_path: Path):
    """Provide a freshly migrated SQLite DatabaseManager isolated per test."""
    db_path = tmp_path / "c11_c15_storage.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    alembic_command.upgrade(_make_alembic_cfg(db_url), "head")
    mgr = DatabaseManager(database_url=db_url)
    try:
        with mgr.session_scope() as db:
            db.add(
                RoadSegment(
                    road_id="NH48_DEL_GUR_01",
                    region_name="Delhi",
                    road_name="NH-48 Delhi-Gurugram Expressway",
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
        yield mgr
    finally:
        mgr.dispose()


# ==============================================================================
# 1. MIGRATION 0002 UPGRADE, DOWNGRADE & POSTGRESQL OFFLINE SQL
# ==============================================================================


def test_alembic_0002_upgrade_downgrade_and_postgres_sql(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify 20261208_0001 -> 20261208_0002 upgrade, -1 downgrade, base downgrade & Postgres DDL."""
    db_url = f"sqlite:///{(tmp_path / 'mig0002.db').as_posix()}"
    cfg = _make_alembic_cfg(db_url)

    alembic_command.upgrade(cfg, "head")
    mgr = DatabaseManager(database_url=db_url)
    try:
        insp = inspect(mgr.engine)
        traffic_cols = {c["name"] for c in insp.get_columns("traffic_observations")}
        assert {"measurement_unit", "source_name", "metadata_json"} <= traffic_cols
        traffic_uqs = {u["name"] for u in insp.get_unique_constraints("traffic_observations")}
        assert "uq_traffic_obs_dataset_sensor_ts" in traffic_uqs

        weather_uqs = {u["name"] for u in insp.get_unique_constraints("weather_observations")}
        assert "uq_weather_obs_source_loc_ts" in weather_uqs

        anomaly_cols = {c["name"]: c for c in insp.get_columns("anomaly_events")}
        assert anomaly_cols["anomaly_score"]["nullable"] is True
        assert "schema_version" in anomaly_cols
        assert "event_category" in anomaly_cols
    finally:
        mgr.dispose()

    # Step down one revision (0002 -> 0001) and back up
    alembic_command.downgrade(cfg, "-1")
    alembic_command.upgrade(cfg, "head")
    alembic_command.downgrade(cfg, "base")
    alembic_command.upgrade(cfg, "head")

    # Emit PostgreSQL SQL for offline verification
    capsys.readouterr()
    pg_buf = io.StringIO()
    pg_cfg = _make_alembic_cfg("postgresql+psycopg://user:pass@localhost:5432/roadguard", output_buf=pg_buf)
    alembic_command.upgrade(pg_cfg, "head", sql=True)
    captured = capsys.readouterr()
    sql_out = pg_buf.getvalue() + "\n" + captured.out
    assert "uq_traffic_obs_dataset_sensor_ts" in sql_out
    assert "uq_weather_obs_source_loc_ts" in sql_out
    assert "ix_predictions_domain_ts" in sql_out


# ==============================================================================
# 2. C11 — TRAFFIC OBSERVATION STORAGE
# ==============================================================================


def test_c11_traffic_observation_storage_and_queries(isolated_db: DatabaseManager) -> None:
    """Verify C11 insert, unmapped road_id=None preservation, time queries, dedup, and validation."""
    base_ts = datetime(2026, 12, 8, 10, 0, tzinfo=timezone.utc)
    records = [
        TrafficObservationInput(
            dataset_id="metr_la",
            sensor_id="773869",
            observed_at_utc=base_ts,
            traffic_speed_mph=58.5,
            road_id=None,  # Honest 0/532 unmapped sensor
            metadata={"lane_count": "unavailable"},
        ),
        TrafficObservationInput(
            dataset_id="metr_la",
            sensor_id="773869",
            observed_at_utc=base_ts + timedelta(minutes=5),
            traffic_speed_mph=54.0,
            road_id="NH48_DEL_GUR_01",
            latitude=28.5450,
            longitude=77.1200,
        ),
    ]

    with isolated_db.session_scope() as db:
        res = save_traffic_observations(db, records)
        assert res["inserted"] == 2
        assert res["skipped_duplicates"] == 0

        # Duplicate skip
        dup_skip = save_traffic_observations(db, [records[0]], on_duplicate="skip")
        assert dup_skip["skipped_duplicates"] == 1

        # Duplicate update
        updated_rec = TrafficObservationInput(
            dataset_id="metr_la",
            sensor_id="773869",
            observed_at_utc=base_ts,
            traffic_speed_mph=59.2,
            road_id=None,
        )
        dup_upd = save_traffic_observations(db, [updated_rec], on_duplicate="update")
        assert dup_upd["updated"] == 1

        # Duplicate error
        with pytest.raises(StorageValidationError, match="Duplicate traffic observation"):
            save_traffic_observations(db, [records[0]], on_duplicate="error")

    # Query back across sessions
    with isolated_db.session_scope() as db:
        all_rows = query_traffic_observations(db, dataset_id="metr_la", sensor_id="773869")
        assert len(all_rows) == 2
        assert all_rows[0]["traffic_speed_mph"] == pytest.approx(59.2)
        assert all_rows[0]["road_id"] is None
        assert all_rows[0]["measurement_unit"] == "mph"

        # Time window & road filter
        filtered = query_traffic_observations(
            db,
            road_id="NH48_DEL_GUR_01",
            start_utc=base_ts + timedelta(minutes=2),
            end_utc=base_ts + timedelta(minutes=10),
        )
        assert len(filtered) == 1
        assert filtered[0]["traffic_speed_mph"] == pytest.approx(54.0)

        # Validation failures: negative speed, nonexistent road_id
        with pytest.raises(StorageValidationError, match="cannot be negative"):
            save_traffic_observations(
                db,
                [
                    TrafficObservationInput(
                        dataset_id="metr_la",
                        sensor_id="773869",
                        observed_at_utc=base_ts + timedelta(minutes=15),
                        traffic_speed_mph=-5.0,
                    )
                ],
            )
        with pytest.raises(StorageValidationError, match="does not exist"):
            save_traffic_observations(
                db,
                [
                    TrafficObservationInput(
                        dataset_id="metr_la",
                        sensor_id="773869",
                        observed_at_utc=base_ts + timedelta(minutes=15),
                        traffic_speed_mph=40.0,
                        road_id="UNKNOWN_ROAD_999",
                    )
                ],
            )


# ==============================================================================
# 3. C12 — WEATHER DATA STORAGE & HONEST UNAVAILABLE GUARD
# ==============================================================================


def test_c12_weather_storage_synthetic_guard_and_unavailable_status(isolated_db: DatabaseManager) -> None:
    """Verify C12 rejects Kaggle/synthetic weather, reports UNAVAILABLE when empty, and stores real observations."""
    with isolated_db.session_scope() as db:
        cov_empty = get_weather_coverage_status(db)
        assert cov_empty["status"] == "UNAVAILABLE"
        assert cov_empty["verified_observation_count"] == 0
        assert cov_empty["external_feed_configured"] is False

        empty_q = query_weather_observations(db, location_name="Delhi")
        assert empty_q["status"] == "UNAVAILABLE"
        assert empty_q["records"] == []

        # Reject synthetic / Kaggle provider
        with pytest.raises(StorageValidationError, match="(?i)synthetic"):
            save_weather_observation(
                db,
                WeatherObservationInput(
                    location_name="Delhi",
                    observed_at_utc="2026-12-08T10:00:00Z",
                    weather_condition="Rainy",
                    source_provider="Kaggle Synthetic Dataset",
                    is_synthetic=False,
                ),
            )
        with pytest.raises(StorageValidationError, match="(?i)synthetic"):
            save_weather_observation(
                db,
                WeatherObservationInput(
                    location_name="Delhi",
                    observed_at_utc="2026-12-08T10:00:00Z",
                    weather_condition="Fog",
                    source_provider="custom_source",
                    is_synthetic=True,
                ),
            )

        # Valid external verified weather observation
        obs = WeatherObservationInput(
            location_name="Delhi",
            observed_at_utc="2026-12-08T10:00:00Z",
            weather_condition="Light Rain",
            source_provider="IMD_AWS_STN_42182",
            precipitation_mm=3.4,
            visibility_m=1800.0,
            road_id="NH48_DEL_GUR_01",
            latitude=28.5450,
            longitude=77.1200,
        )
        ins = save_weather_observation(db, obs)
        assert ins["status"] == "INSERTED"
        dup = save_weather_observation(db, obs, on_duplicate="skip")
        assert dup["status"] == "SKIPPED_DUPLICATE"

    with isolated_db.session_scope() as db:
        cov = get_weather_coverage_status(db)
        assert cov["status"] == "OK"
        assert cov["verified_observation_count"] == 1
        q = query_weather_observations(db, road_id="NH48_DEL_GUR_01")
        assert q["status"] == "OK"
        assert len(q["records"]) == 1
        assert q["records"][0]["weather_condition"] == "Light Rain"


# ==============================================================================
# 4. C13 — ACCIDENT RECORD STORAGE & MORTH 2024 CSV INGESTION
# ==============================================================================


def test_c13_accident_record_storage_and_morth_csv_ingest(isolated_db: DatabaseManager) -> None:
    """Verify real MoRTH 2024 CSV ingestion (50 cities) + linked road accidents + duplicate/FK handling."""
    csv_path = PROJECT_ROOT / "datasets" / "processed" / "accident_risk" / "indian_city_annual_risk_profile.csv"
    assert csv_path.exists()

    with isolated_db.session_scope() as db:
        ing = ingest_morth_city_risk_csv(db, csv_path)
        assert ing["inserted"] == 50
        assert ing["skipped_duplicates"] == 0

        # Idempotent re-ingestion
        reing = ingest_morth_city_risk_csv(db, csv_path)
        assert reing["inserted"] == 0
        assert reing["skipped_duplicates"] == 50

        # Also save a road-linked geocoded accident record
        linked = AccidentRecordInput(
            source_record_key="nhai_audit_2025_nh48_001",
            source_dataset="nhai_verified_blackspot",
            city_or_state="Delhi",
            report_year=2025,
            road_id="NH48_DEL_GUR_01",
            accidents_count=12,
            fatalities_count=4,
            severity_label="Fatal",
            latitude=28.5450,
            longitude=77.1200,
        )
        res = save_accident_records(db, [linked])
        assert res["inserted"] == 1

        # Missing road_id rejection
        with pytest.raises(StorageValidationError, match="does not exist"):
            save_accident_records(
                db,
                [
                    AccidentRecordInput(
                        source_record_key="bad_road_key",
                        source_dataset="test",
                        city_or_state="Delhi",
                        road_id="NO_SUCH_ROAD",
                    )
                ],
            )

    with isolated_db.session_scope() as db:
        morth_delhi = query_accident_records(
            db,
            city_or_state="Delhi",
            source_dataset="indian_city_annual_risk_profile.csv",
        )
        assert len(morth_delhi) == 1
        assert morth_delhi[0]["road_id"] is None
        assert morth_delhi[0]["report_year"] == 2024
        assert morth_delhi[0]["accidents_count"] > 0

        road_linked = query_accident_records(db, road_id="NH48_DEL_GUR_01")
        assert len(road_linked) == 1
        assert road_linked[0]["fatalities_count"] == 4


# ==============================================================================
# 5. C14 — PREDICTION STORAGE (REAL GROUP A TRAFFIC & RISK INFERENCE)
# ==============================================================================


def test_c14_prediction_storage_with_real_group_a_outputs(isolated_db: DatabaseManager) -> None:
    """Verify lossless DB persistence of real Group A traffic forecast & accident risk predictions."""
    tf_tool = execute_validated_tool(
        "get_traffic_forecast",
        {"dataset_id": "metr_la", "model": "xgboost", "horizon_minutes": 15, "sensor_id": "773869", "test_index": 0},
    )
    assert tf_tool["status"] == "OK"
    tf_pred = tf_tool["data"]

    risk_args = {
        "model_id": "logistic_regression",
        "Weather": "Rainy",
        "Road_Type": "Highway",
        "Time_of_Day": "Night",
        "Traffic_Density": 2.0,
        "Speed_Limit": 100.0,
        "Number_of_Vehicles": 18.0,
        "Driver_Alcohol": 0.0,
        "Road_Condition": "Wet",
        "Vehicle_Type": "Car",
        "Driver_Age": 32.0,
        "Driver_Experience": 8.0,
        "Road_Light_Condition": "No Light",
    }
    rk_tool = execute_validated_tool("get_accident_risk", risk_args)
    assert rk_tool["status"] == "OK"
    rk_pred = rk_tool["data"]

    with isolated_db.session_scope() as db:
        tf_saved = save_traffic_forecast_prediction(db, tf_pred, input_payload={"sensor_id": "773869"})
        assert tf_saved["status"] == "INSERTED"
        assert tf_saved["prediction"]["road_id"] is None
        assert tf_saved["prediction"]["target_unit"] == "mph"
        assert tf_saved["prediction"]["horizon_minutes"] == 15

        rk_saved = save_accident_risk_prediction(db, rk_pred, input_payload=risk_args, is_hypothetical=True)
        assert rk_saved["status"] == "INSERTED"
        assert rk_saved["prediction"]["is_hypothetical"] is True
        assert rk_saved["prediction"]["domain"] == "accident_risk"

        # Duplicate check
        dup = save_traffic_forecast_prediction(db, tf_pred, on_duplicate="skip")
        assert dup["status"] == "SKIPPED_DUPLICATE"
        with pytest.raises(StorageValidationError, match="Duplicate prediction_id"):
            save_accident_risk_prediction(db, rk_pred, on_duplicate="error")

    with isolated_db.session_scope() as db:
        obs_only = query_predictions(db, include_hypothetical=False)
        assert len(obs_only) == 1
        assert obs_only[0]["domain"] == "traffic_forecasting"

        all_preds = query_predictions(db, include_hypothetical=True)
        assert len(all_preds) == 2

        joined = get_prediction_with_explanations(db, tf_pred["prediction_id"])
        assert joined is not None
        assert joined["predicted_value"] == pytest.approx(tf_pred["predicted_value"])
        assert joined["explanations"] == []


# ==============================================================================
# 6. C15 — ANOMALY EVENTS & EXPLANATIONS STORAGE
# ==============================================================================


def test_c15_anomaly_and_explanation_storage_contracts(isolated_db: DatabaseManager) -> None:
    """Verify C15 anomaly outage/confirmed-incident guards and real SHAP explanation linking."""
    # Real Group A anomaly event contracts
    normal_ev = build_anomaly_event(
        dataset_id="metr_la",
        sensor_id="773869",
        timestamp="2026-12-08T10:15:00Z",
        observed_speed_mph=31.0,
        expected_baseline_speed_mph=60.0,
        clean_speed_change_mph=-29.0,
        anomaly_score=0.72,
        detection_threshold=0.55,
        model_name="isolation_forest",
        model_version="A30.metr_la.1",
        consecutive_anomalous_steps=3,
        persistence_steps=3,
    )
    outage_ev = build_anomaly_event(
        dataset_id="metr_la",
        sensor_id="773869",
        timestamp="2026-12-08T10:20:00Z",
        observed_speed_mph=0.0,
        expected_baseline_speed_mph=60.0,
        clean_speed_change_mph=0.0,
        anomaly_score=None,
        detection_threshold=0.55,
        model_name="isolation_forest",
        model_version="A30.metr_la.1",
    )

    # Real Group A Risk + Standardized Local SHAP Explanation
    explainer = RoadguardExplainer()
    risk_pred, local_exp = explainer.explain_risk_local(
        {
            "Weather": "Rainy",
            "Road_Type": "Highway",
            "Time_of_Day": "Night",
            "Traffic_Density": 2.0,
            "Speed_Limit": 90.0,
            "Number_of_Vehicles": 12.0,
            "Driver_Alcohol": 0.0,
            "Road_Condition": "Wet",
            "Vehicle_Type": "Car",
            "Driver_Age": 29.0,
            "Driver_Experience": 6.0,
            "Road_Light_Condition": "No Light",
        },
        model_id="logistic_regression",
        top_k=5,
    )
    std_exp = standardize_explanation(
        local_exp,
        top_k=5,
        prediction_reference={
            "relative_risk_score": risk_pred.relative_risk_score,
            "risk_category": risk_pred.risk_category,
        },
    )

    with isolated_db.session_scope() as db:
        ev1 = save_anomaly_event(db, normal_ev.to_dict())
        assert ev1["status"] == "INSERTED"
        assert ev1["event"]["is_confirmed_incident"] is False
        assert ev1["event"]["detection_status"] == "POSSIBLE_TRAFFIC_DISRUPTION"

        ev2 = save_anomaly_event(db, outage_ev.to_dict())
        assert ev2["status"] == "INSERTED"
        assert ev2["event"]["detection_status"] == "SENSOR_OUTAGE_EXCLUDED"
        assert ev2["event"]["anomaly_score"] is None

        # Reject fabricated CONFIRMED_INCIDENT
        with pytest.raises(StorageValidationError, match="CONFIRMED_INCIDENT"):
            save_anomaly_event(
                db,
                {
                    **normal_ev.to_dict(),
                    "event_id": "bad_confirmed_incident",
                    "detection_status": "CONFIRMED_INCIDENT",
                },
            )

        # Save prediction + linked local SHAP explanation
        save_accident_risk_prediction(db, risk_pred.to_dict(), is_hypothetical=True)
        exp_saved = save_explanation(db, std_exp.to_dict(), prediction_id=risk_pred.prediction_id)
        assert exp_saved["status"] == "INSERTED"
        assert exp_saved["explanation"]["is_causal"] is False
        assert exp_saved["explanation"]["domain"] == "accident_risk"
        assert len(exp_saved["explanation"]["feature_attributions"]) >= 1

        # Reject orphan explanation and nonexistent prediction FK
        with pytest.raises(StorageValidationError, match="either prediction_id or anomaly_event_id"):
            save_explanation(db, {**std_exp.to_dict(), "explanation_id": "orphan_exp"})
        with pytest.raises(StorageValidationError, match="does not exist"):
            save_explanation(db, {**std_exp.to_dict(), "explanation_id": "bad_fk_exp"}, prediction_id="missing_pred")

    with isolated_db.session_scope() as db:
        anoms = query_anomaly_events(db, dataset_id="metr_la", sensor_id="773869")
        assert len(anoms) == 2

        joined = get_prediction_with_explanations(db, risk_pred.prediction_id)
        assert joined is not None
        assert len(joined["explanations"]) == 1
        assert joined["explanations"][0]["explanation_id"] == std_exp.explanation_id

        exps = query_explanations(db, domain="accident_risk")
        assert len(exps) == 1
        assert exps[0]["is_causal"] is False
