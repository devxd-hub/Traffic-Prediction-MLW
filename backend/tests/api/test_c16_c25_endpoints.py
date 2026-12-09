"""Comprehensive Endpoint, Integration, Schema, Auth & Error Tests for Milestone C.4 (C16–C25)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from fastapi.testclient import TestClient
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import Settings  # noqa: E402
from backend.app.database import DatabaseManager, reset_db_manager  # noqa: E402
from backend.app.intelligence.orchestrator import RoadguardOrchestrator  # noqa: E402
from backend.app.llm.provider import (  # noqa: E402
    ChatMessage,
    LLMProvider,
    LLMProviderConfig,
    LLMProviderUnavailableError,
    LLMResponse,
)
from backend.app.main import create_app  # noqa: E402
from backend.app.models import RoadSegment  # noqa: E402
from backend.app.services.accidents import AccidentRecordInput, save_accident_records  # noqa: E402
from backend.app.services.predictions import save_accident_risk_prediction  # noqa: E402
from backend.app.services.traffic import TrafficObservationInput, save_traffic_observations  # noqa: E402

VALID_RISK_PAYLOAD: Dict[str, Any] = {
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


class _StubLLMProvider(LLMProvider):
    """Deterministic LLM stub for isolated route tests (real RAG/ML tools still execute)."""

    def __init__(self, *, fail: bool = False) -> None:
        self._cfg = LLMProviderConfig(provider="gemini", model_name="gemini-stub-test")
        self._fail = fail

    @property
    def config(self) -> LLMProviderConfig:
        return self._cfg

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        system_instruction: Optional[str] = None,
        tools: Optional[Sequence[Any]] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        response_mime_type: Optional[str] = None,
    ) -> LLMResponse:
        if self._fail:
            raise LLMProviderUnavailableError("Stubbed LLM outage (credentials missing / 503).")
        prompt_txt = "\n".join(m.content for m in messages)
        if "[1]" in prompt_txt:
            reply = "Based on retrieved ROADGUARD guidelines [1], speed compliance and helmet enforcement reduce severe crashes."
        else:
            reply = "Based on the session's observed Group A forecast output, sensor speed remains within expected highway bounds."
        return LLMResponse(
            text=reply,
            tool_calls=[],
            model_name=self._cfg.model_name,
            provider=self._cfg.provider,
        )


def _make_alembic_cfg(db_url: str) -> AlembicConfig:
    cfg = AlembicConfig(str(PROJECT_ROOT / "backend" / "alembic.ini"))
    cfg.set_main_option("script_location", str(PROJECT_ROOT / "backend" / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


@pytest.fixture()
def seeded_api_client(tmp_path: Path):
    """Create a FastAPI TestClient backed by a migrated, seeded isolated SQLite DB."""
    reset_db_manager()
    db_file = tmp_path / "api_c16_c25.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    alembic_command.upgrade(_make_alembic_cfg(db_url), "head")

    mgr = DatabaseManager(database_url=db_url)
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
        db.flush()

        save_traffic_observations(
            db,
            [
                TrafficObservationInput(
                    dataset_id="metr_la",
                    sensor_id="773869",
                    observed_at_utc=datetime(2026, 12, 8, 10, 0, tzinfo=timezone.utc),
                    traffic_speed_mph=61.5,
                    road_id=None,
                ),
                TrafficObservationInput(
                    dataset_id="metr_la",
                    sensor_id="773869",
                    observed_at_utc=datetime(2026, 12, 8, 10, 5, tzinfo=timezone.utc),
                    traffic_speed_mph=59.0,
                    road_id="NH48_DEL_GUR_01",
                    latitude=28.5450,
                    longitude=77.1200,
                ),
            ],
        )
        save_accident_risk_prediction(
            db,
            {
                "prediction_id": "seeded-risk-nh48-001",
                "road_or_geographical_identifier": "NH48_DEL_GUR_01",
                "prediction_timestamp": "2026-12-08T10:00:00Z",
                "relative_risk_score": 0.64,
                "predicted_class": 1,
                "decision_threshold": 0.5,
                "risk_category": "high_relative_risk",
                "model_name": "logistic_regression",
                "model_version": "A26.lr.1",
                "calibration_status": "NOT_CALIBRATED",
            },
            is_hypothetical=True,
        )
        save_accident_records(
            db,
            [
                AccidentRecordInput(
                    source_record_key="nhai_nh48_001",
                    source_dataset="nhai_verified_blackspot",
                    city_or_state="Delhi",
                    report_year=2024,
                    road_id="NH48_DEL_GUR_01",
                    accidents_count=9,
                    fatalities_count=3,
                    latitude=28.5450,
                    longitude=77.1200,
                )
            ],
        )
    mgr.dispose()

    settings = Settings(app_env="test", database_url=db_url)
    app_inst = create_app(settings=settings)
    with TestClient(app_inst) as client:
        yield client, app_inst
    reset_db_manager()


# ==============================================================================
# 1. OPENAPI DISCOVERY & AUTHENTICATION BEHAVIOR
# ==============================================================================


def test_openapi_schema_and_api_key_authentication(tmp_path: Path) -> None:
    """Verify all C16–C25 endpoints register in OpenAPI and respect optional X-API-Key guard."""
    reset_db_manager()
    settings = Settings(
        app_env="test",
        database_url=f"sqlite:///{(tmp_path / 'auth.db').as_posix()}",
        api_key_header_enabled=True,
        api_access_key="rg-test-key-42",
    )
    app_inst = create_app(settings=settings)
    with TestClient(app_inst) as client:
        spec = client.get("/api/v1/openapi.json").json()
        paths = set(spec["paths"].keys())
        expected_paths = {
            "/api/v1/health",
            "/api/v1/system/info",
            "/api/v1/system/validate",
            "/api/v1/traffic/forecast",
            "/api/v1/traffic/history",
            "/api/v1/risk/predict",
            "/api/v1/risk/hotspots",
            "/api/v1/risk/explain",
            "/api/v1/anomalies/detect",
            "/api/v1/anomalies/events",
            "/api/v1/knowledge/search",
            "/api/v1/ai/chat",
            "/api/v1/scenarios/simulate",
            "/api/v1/reports/generate",
        }
        assert expected_paths <= paths

        # Health remains accessible without API key
        assert client.get("/api/v1/health").status_code == 200

        # Protected endpoints reject missing or invalid API key with 401
        r_no_key = client.post("/api/v1/traffic/forecast", json={"dataset_id": "metr_la"})
        assert r_no_key.status_code == 401
        assert r_no_key.json()["error"]["code"] == "UNAUTHORIZED"

        r_bad_key = client.post(
            "/api/v1/traffic/forecast",
            headers={"X-API-Key": "wrong-secret"},
            json={"dataset_id": "metr_la"},
        )
        assert r_bad_key.status_code == 401

        # Valid key passes authentication (reaches handler & returns 200)
        r_ok = client.post(
            "/api/v1/traffic/forecast",
            headers={"X-API-Key": "rg-test-key-42"},
            json={"dataset_id": "metr_la", "model": "xgboost", "horizon_minutes": 15, "sensor_id": "773869"},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["data"]["sensor_id"] == "773869"
    reset_db_manager()


# ==============================================================================
# 2. C16 & C17 — TRAFFIC FORECAST & TRAFFIC HISTORY APIS
# ==============================================================================


def test_c16_c17_traffic_forecast_and_history_endpoints(seeded_api_client, tmp_path: Path) -> None:
    """Test real Group A traffic forecast (+ persist), blocked graph models, bad IDs & history queries."""
    client, _ = seeded_api_client

    # C16 valid forecast + persist=True
    r_fc = client.post(
        "/api/v1/traffic/forecast",
        json={
            "dataset_id": "metr_la",
            "model": "xgboost",
            "horizon_minutes": 15,
            "sensor_id": "773869",
            "test_index": 0,
            "persist": True,
        },
    )
    assert r_fc.status_code == 200
    body = r_fc.json()
    assert body["success"] is True
    assert body["data"]["persisted"] is True
    assert body["data"]["target_unit"] == "mph"
    assert body["data"]["road_id"] is None

    # C16 blocked graph model -> 503 SERVICE_UNAVAILABLE
    r_blk = client.post(
        "/api/v1/traffic/forecast",
        json={"dataset_id": "metr_la", "model": "graph_wavenet", "horizon_minutes": 15},
    )
    assert r_blk.status_code == 503
    assert r_blk.json()["error"]["code"] == "SERVICE_UNAVAILABLE"

    # C16 unknown sensor_id -> 404 NOT_FOUND; path traversal identifier -> 422
    r_unk = client.post(
        "/api/v1/traffic/forecast",
        json={"dataset_id": "metr_la", "sensor_id": "999999999"},
    )
    assert r_unk.status_code == 404
    r_bad_id = client.post(
        "/api/v1/traffic/forecast",
        json={"dataset_id": "metr_la", "sensor_id": "../bad"},
    )
    assert r_bad_id.status_code == 422

    # C17 traffic history queries (seeded + missing filter + invalid time range)
    r_hist = client.get(
        "/api/v1/traffic/history",
        params={"dataset_id": "metr_la", "sensor_id": "773869", "limit": 10},
    )
    assert r_hist.status_code == 200
    assert r_hist.json()["data"]["count"] == 2

    r_empty = client.get("/api/v1/traffic/history", params={"sensor_id": "no_such_sensor"})
    assert r_empty.status_code == 200
    assert r_empty.json()["data"]["count"] == 0

    r_inv_win = client.get(
        "/api/v1/traffic/history",
        params={"start_utc": "2026-12-08T12:00:00Z", "end_utc": "2026-12-08T09:00:00Z"},
    )
    assert r_inv_win.status_code == 422

    # Uninitialized DB -> 503 on history
    no_db_app = create_app(
        settings=Settings(app_env="test", database_url=f"sqlite:///{(tmp_path / 'empty_unmig.db').as_posix()}")
    )
    with TestClient(no_db_app) as no_db_client:
        r_unmig = no_db_client.get("/api/v1/traffic/history")
        assert r_unmig.status_code == 503


# ==============================================================================
# 3. C18, C19, C20 & C21 — RISK, HOTSPOTS, EXPLAINABILITY & ANOMALY APIS
# ==============================================================================


def test_c18_to_c21_risk_hotspots_explain_and_anomalies(seeded_api_client) -> None:
    """Verify real A28 risk scoring, A33/A36 SHAP, SRID 4326 hotspots & A32 anomaly storage."""
    client, _ = seeded_api_client

    # C18 Risk Predict (+ persist=True)
    r_risk = client.post("/api/v1/risk/predict", json={**VALID_RISK_PAYLOAD, "persist": True})
    assert r_risk.status_code == 200
    rk = r_risk.json()["data"]
    assert rk["is_hypothetical"] is True
    assert "NOT_CALIBRATED" in rk["calibration_status"]
    assert rk["persisted"] is True

    # C18 invalid category & missing required field -> 422
    assert client.post("/api/v1/risk/predict", json={**VALID_RISK_PAYLOAD, "Road_Light_Condition": "Disco"}).status_code == 422
    assert client.post("/api/v1/risk/predict", json={"Weather": "Rainy"}).status_code == 422

    # C19 Risk Hotspots (bbox hit + empty bbox + invalid WGS84 bounds)
    r_hot = client.get(
        "/api/v1/risk/hotspots",
        params={"min_lat": 28.50, "min_lon": 77.08, "max_lat": 28.60, "max_lon": 77.18},
    )
    assert r_hot.status_code == 200
    hd = r_hot.json()["data"]
    assert hd["srid"] == 4326
    assert hd["total_road_hotspots"] == 1
    spot = hd["hotspots"][0]
    assert spot["road_id"] == "NH48_DEL_GUR_01"
    assert spot["predicted_risk"]["prediction_id"] == "seeded-risk-nh48-001"
    assert spot["historical_accident_summary"]["total_accidents_reported"] == 9
    assert spot["is_confirmed_accident_location"] is True

    r_far = client.get(
        "/api/v1/risk/hotspots",
        params={"latitude": 0.0, "longitude": 0.0, "radius_m": 1000.0},
    )
    assert r_far.status_code == 200
    assert r_far.json()["data"]["total_road_hotspots"] == 0

    assert client.get("/api/v1/risk/hotspots", params={"latitude": 120.0, "longitude": 77.1}).status_code == 422
    assert client.get("/api/v1/risk/hotspots", params={"min_lat": 29.0, "min_lon": 77.0, "max_lat": 28.0, "max_lon": 77.5}).status_code == 422

    # C20 Risk Explain (+ persist=True)
    r_exp = client.post("/api/v1/risk/explain", json={**VALID_RISK_PAYLOAD, "persist": True})
    assert r_exp.status_code == 200
    ed = r_exp.json()["data"]
    assert ed["is_causal"] is False
    assert ed["persisted"] is True
    assert len(ed["explanation"]["top_drivers"]) >= 1

    # C21 Anomaly Detect (normal test_index persist=True + sensor outage zeros + invalid dual mode)
    r_anom = client.post(
        "/api/v1/anomalies/detect",
        json={"dataset_id": "metr_la", "sensor_id": "773869", "test_index": 0, "persist": True},
    )
    assert r_anom.status_code == 200
    ad = r_anom.json()["data"]
    assert ad["is_confirmed_incident"] is False
    assert ad["persisted"] is True
    assert ad["event"].get("event_category") != "CONFIRMED_INCIDENT"
    assert ad["event"].get("detection_status") != "CONFIRMED_INCIDENT"

    outage_steps = [
        {"timestamp": "2026-12-08T10:00:00Z", "traffic_speed": 0.0},
        {"timestamp": "2026-12-08T10:05:00Z", "traffic_speed": 0.0},
        {"timestamp": "2026-12-08T10:10:00Z", "traffic_speed": 0.0},
    ]
    r_out = client.post(
        "/api/v1/anomalies/detect",
        json={"dataset_id": "metr_la", "sensor_id": "773869", "observations": outage_steps, "persist": True},
    )
    assert r_out.status_code == 200
    assert r_out.json()["data"]["event"]["detection_status"] == "SENSOR_OUTAGE_EXCLUDED"
    assert r_out.json()["data"]["event"]["anomaly_score"] is None

    # List stored anomaly events -> both persisted events appear
    r_evs = client.get("/api/v1/anomalies/events", params={"dataset_id": "metr_la", "sensor_id": "773869"})
    assert r_evs.status_code == 200
    assert r_evs.json()["data"]["count"] == 2


# ==============================================================================
# 4. C22 & C23 — KNOWLEDGE SEARCH & AI CHAT ORCHESTRATION APIS
# ==============================================================================


def test_c22_c23_knowledge_search_and_ai_chat(seeded_api_client, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify real Hybrid RAG retrieval + multi-turn AI orchestration + mocked/unavailable LLM."""
    client, app_inst = seeded_api_client

    # C22 real Hybrid RRF knowledge search
    r_kb = client.post(
        "/api/v1/knowledge/search",
        json={"query": "Motor Vehicles Act speed limits penalty", "top_k": 3},
    )
    assert r_kb.status_code == 200
    kd = r_kb.json()["data"]
    assert kd["total_hits"] >= 1
    assert len(kd["citations"]) >= 1

    # C22 validation & unavailable RAG failure
    assert client.post("/api/v1/knowledge/search", json={"query": " ", "top_k": 3}).status_code == 422

    def _boom_rag(*args, **kwargs):
        raise RuntimeError("Qdrant store locked")

    with monkeypatch.context() as mp:
        mp.setattr("backend.app.api.v1.routes.ai.retrieve_guidelines_with_chunks", _boom_rag)
        r_kb_down = client.post("/api/v1/knowledge/search", json={"query": "speed limit"})
        assert r_kb_down.status_code == 503

    # C23 multi-turn AI chat using StubLLMProvider + real RAG/forecast tools
    app_inst.state.orchestrator = RoadguardOrchestrator(provider=_StubLLMProvider(fail=False))
    r_chat1 = client.post(
        "/api/v1/ai/chat",
        json={"message": "What do speed limits say in safety guidelines?"},
    )
    assert r_chat1.status_code == 200
    c1 = r_chat1.json()["data"]
    sid = c1["session_id"]
    assert c1["intent"] in ("safety_guidance", "general_road_safety")
    assert c1["session_turns_count"] == 1
    assert len(c1["citations"]) >= 1

    # Follow-up reusing session_id
    r_chat2 = client.post(
        "/api/v1/ai/chat",
        json={"message": "Forecast speed on metr_la sensor 773869 at 15m", "session_id": sid},
    )
    assert r_chat2.status_code == 200
    c2 = r_chat2.json()["data"]
    assert c2["session_id"] == sid
    assert c2["session_turns_count"] == 2
    assert "773869" in c2["discussed_sensors"]

    # C23 unavailable LLM provider -> 503
    app_inst.state.orchestrator = RoadguardOrchestrator(provider=_StubLLMProvider(fail=True))
    r_down = client.post("/api/v1/ai/chat", json={"message": "Forecast sensor 773869"})
    assert r_down.status_code == 503
    assert r_down.json()["error"]["code"] == "SERVICE_UNAVAILABLE"


# ==============================================================================
# 5. C24 & C25 — SCENARIO SIMULATION & REPORT GENERATION APIS
# ==============================================================================


def test_c24_c25_scenario_simulation_and_reports(seeded_api_client) -> None:
    """Verify counterfactual hypothetical labeling, unsupported rejection, and report traceability."""
    client, _ = seeded_api_client

    # C24 valid accident_risk increased_rainfall scenario
    base_risk_12 = {k: v for k, v in VALID_RISK_PAYLOAD.items() if k != "model_id"}
    r_sc = client.post(
        "/api/v1/scenarios/simulate",
        json={
            "scenario_type": "increased_rainfall",
            "domain": "accident_risk",
            "model_id": "logistic_regression",
            "baseline_input": {**base_risk_12, "Weather": "Clear", "Road_Condition": "Dry"},
            "include_explanation": True,
            "include_knowledge": False,
        },
    )
    assert r_sc.status_code == 200
    sc = r_sc.json()["data"]
    assert sc["is_hypothetical"] is True
    assert len(sc["feature_changes"]) >= 1
    assert sc["baseline_prediction"]["prediction_id"] != sc["scenario_prediction"]["prediction_id"]

    # C24 unsupported scenario on traffic_forecasting -> 422
    r_unsup = client.post(
        "/api/v1/scenarios/simulate",
        json={
            "scenario_type": "increased_rainfall",
            "domain": "traffic_forecasting",
            "baseline_input": {},
        },
    )
    assert r_unsup.status_code == 422

    # C25 valid traffic_forecasting report generated from live Group A forecast
    r_rep = client.post(
        "/api/v1/reports/generate",
        json={
            "report_type": "traffic_forecasting",
            "forecast_request": {"dataset_id": "metr_la", "model": "xgboost", "horizon_minutes": 15, "sensor_id": "773869"},
            "include_markdown": True,
        },
    )
    assert r_rep.status_code == 200
    rep = r_rep.json()["data"]
    assert rep["validation"]["valid"] is True
    assert "Sensor 773869" in rep["report"]["title"]
    assert rep["markdown"] and "# ROADGUARD Traffic Speed Forecast Report" in rep["markdown"]

    # C25 missing required report fields -> 422
    assert client.post("/api/v1/reports/generate", json={"report_type": "general_road_safety"}).status_code == 422
