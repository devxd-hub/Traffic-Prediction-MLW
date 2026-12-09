"""Cross-Group System Integration Tests Connecting Group A, Group B & Group C (C40–C44)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Sequence

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from fastapi.testclient import TestClient
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import Settings, reset_settings_cache  # noqa: E402
from backend.app.database import DatabaseManager, reset_db_manager  # noqa: E402
from backend.app.intelligence.orchestrator import RoadguardOrchestrator  # noqa: E402
from backend.app.llm.provider import (  # noqa: E402
    ChatMessage,
    LLMProvider,
    LLMProviderConfig,
    LLMProviderUnavailableError,
    LLMResponse,
)
from backend.app.llm.tools import execute_validated_tool  # noqa: E402
from backend.app.ml.traffic.inference import ArtifactNotFoundError, TrafficForecastEngine  # noqa: E402
from backend.app.models import RoadSegment  # noqa: E402
from backend.app.rag.citations import Citation, validate_citations  # noqa: E402
from backend.app.llm.tools.registry import retrieve_guidelines_with_chunks  # noqa: E402
from backend.app.services.ai_audit import query_conversation_audit  # noqa: E402
from backend.app.services.explanations import query_explanations  # noqa: E402
from backend.app.services.predictions import get_prediction_with_explanations  # noqa: E402
from backend.app.services.traffic import TrafficObservationInput, save_traffic_observations  # noqa: E402
from backend.app.main import create_app  # noqa: E402

BASELINE_RISK_12: Dict[str, Any] = {
    "Weather": "Clear",
    "Road_Type": "Highway",
    "Time_of_Day": "Night",
    "Traffic_Density": 1.0,
    "Speed_Limit": 100.0,
    "Number_of_Vehicles": 12.0,
    "Driver_Alcohol": 0.0,
    "Road_Condition": "Dry",
    "Vehicle_Type": "Car",
    "Driver_Age": 32.0,
    "Driver_Experience": 8.0,
    "Road_Light_Condition": "No Light",
}


class _DeterministicIntegrationLLM(LLMProvider):
    """Deterministic LLM stub for isolated orchestration verification when GEMINI_API_KEY is absent."""

    def __init__(self, *, fail: bool = False) -> None:
        self._cfg = LLMProviderConfig(provider="gemini", model_name="gemini-integration-stub")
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
            raise LLMProviderUnavailableError("Simulated LLM outage (503).")
        txt = "\n".join(m.content for m in messages)
        if "[1]" in txt:
            ans = (
                "Under authoritative Indian road-safety guidelines [1], speed limits and enforcement rules "
                "apply to prevent high-severity corridor crashes."
            )
        else:
            ans = "Based on verified telemetry in this session, sensor predictions remain within expected highway bounds."
        return LLMResponse(
            text=ans,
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
def integrated_system(tmp_path: Path):
    """Full ROADGUARD FastAPI + Alembic SQLite + Seeded Road/Traffic DB with Auth Enabled."""
    reset_db_manager()
    reset_settings_cache()
    db_file = tmp_path / "c40_c44_system.db"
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
                    observed_at_utc=datetime(2026, 12, 9, 5, 45, tzinfo=timezone.utc),
                    traffic_speed_mph=62.5,
                    road_id=None,
                ),
                TrafficObservationInput(
                    dataset_id="metr_la",
                    sensor_id="773869",
                    observed_at_utc=datetime(2026, 12, 9, 5, 50, tzinfo=timezone.utc),
                    traffic_speed_mph=60.8,
                    road_id="NH48_DEL_GUR_01",
                    latitude=28.5450,
                    longitude=77.1200,
                ),
            ],
        )
    mgr.dispose()

    settings = Settings(
        app_env="test",
        database_url=db_url,
        auth_required=True,
        allow_self_registration=True,
        jwt_secret_key="c40-c44-integration-test-jwt-secret-32chars!!",
        cors_origins=["http://localhost:3000"],
        rate_limit_enabled=True,
        rate_limit_requests_per_minute=300,
    )
    app_inst = create_app(settings=settings)
    with TestClient(app_inst) as client:
        yield client, app_inst, db_url
    reset_db_manager()
    reset_settings_cache()


# ==============================================================================
# 1. C40–C43 — MODULE BOUNDARY & CONTRACT VERIFICATION
# ==============================================================================


def test_c40_ml_artifact_paths_and_missing_artifact_error(tmp_path: Path) -> None:
    """Verify Group A inference loads real artifacts, checks feature schema, and fails fast if missing."""
    missing_engine = TrafficForecastEngine(models_dir=tmp_path / "missing_models")
    with pytest.raises(ArtifactNotFoundError, match="directory not found"):
        missing_engine.load_dataset("metr_la")

    live_engine = TrafficForecastEngine(supported_horizons=(15, 30, 60))
    bundle = live_engine.load_dataset("metr_la")
    assert "773869" in bundle.sensor_index_map
    assert 15 in bundle.models_by_horizon and 30 in bundle.models_by_horizon and 60 in bundle.models_by_horizon


def test_c42_c43_rag_metadata_preservation_and_tool_security() -> None:
    """Verify source/page metadata flows end-to-end through RAG & arbitrary tools remain blocked."""
    bundle, cits, emb = retrieve_guidelines_with_chunks("Motor Vehicles Act speeding penalty", top_k=3)
    assert len(bundle.selected_chunks) >= 1
    assert len(cits) >= 1
    for cit in cits:
        assert cit.doc_id and cit.chunk_id and cit.source and cit.title
        assert cit.page is not None and cit.page >= 1

    val = validate_citations(
        cits,
        bundle.selected_chunks,
        answer_text="Speeding offences carry statutory penalties under Motor Vehicles Act [1].",
        embedding_service=emb,
    )
    assert val.metadata_all_valid is True
    assert val.dangling_markers_in_text == []

    # LLM / external caller cannot execute unapproved system tools
    bad_tool = execute_validated_tool("run_arbitrary_command", {"cmd": "dir"})
    assert bad_tool["status"] == "ERROR"
    assert "Unauthorized or unknown tool" in bad_tool["error"]


# ==============================================================================
# 2. C44 — COMPLETE AUTHENTICATED 8-WORKFLOW END-TO-END INTEGRATION SUITE
# ==============================================================================


def test_c44_all_eight_end_to_end_workflows_and_contracts(integrated_system) -> None:
    """Execute all 8 ROADGUARD workflows end-to-end across Auth, ML, Explainability, RAG, AI DB Audit, Scenarios & Reports."""
    client, app_inst, db_url = integrated_system

    # Authenticate standard user via C26 registration + login
    r_reg = client.post(
        "/api/v1/auth/register",
        json={
            "email": "e2e.analyst@roadguard.local",
            "full_name": "E2E Integration Analyst",
            "password": "IntegrationPass!2026",
        },
    )
    assert r_reg.status_code == 201
    r_login = client.post(
        "/api/v1/auth/login",
        json={"email": "e2e.analyst@roadguard.local", "password": "IntegrationPass!2026"},
    )
    assert r_login.status_code == 200
    token = r_login.json()["data"]["access_token"]
    user_id = r_login.json()["data"]["user"]["user_id"]
    hdr = {"Authorization": f"Bearer {token}"}

    # Workflow 1 — Traffic forecast request (+ DB persistence + model_version contract)
    w1 = client.post(
        "/api/v1/traffic/forecast",
        headers=hdr,
        json={"dataset_id": "metr_la", "model": "xgboost", "horizon_minutes": 15, "sensor_id": "773869", "persist": True},
    )
    assert w1.status_code == 200
    w1_data = w1.json()["data"]
    assert w1_data["persisted"] is True
    assert w1_data["target_unit"] == "mph"
    assert w1_data["road_id"] is None
    assert w1_data["model_name"] and w1_data["model_version"]

    # Workflow 2 — Accident-risk request (+ DB persistence + calibration disclaimer)
    w2 = client.post(
        "/api/v1/risk/predict",
        headers=hdr,
        json={"model_id": "logistic_regression", **BASELINE_RISK_12, "persist": True},
    )
    assert w2.status_code == 200
    w2_data = w2.json()["data"]
    assert w2_data["persisted"] is True
    assert w2_data["is_hypothetical"] is True
    assert "NOT_CALIBRATED" in w2_data["calibration_status"]

    # Workflow 3 — Risk explanation request (C41 lossless DB linkage check)
    w3 = client.post(
        "/api/v1/risk/explain",
        headers=hdr,
        json={"model_id": "logistic_regression", **BASELINE_RISK_12, "persist": True},
    )
    assert w3.status_code == 200
    w3_data = w3.json()["data"]
    assert w3_data["is_causal"] is False
    assert w3_data["persisted"] is True
    exp_pred_id = w3_data["prediction"]["prediction_id"]
    exp_id = w3_data["explanation"]["explanation_id"]

    # Workflow 4 — Historical traffic request (chronological + UTC verified)
    w4 = client.get(
        "/api/v1/traffic/history",
        headers=hdr,
        params={"dataset_id": "metr_la", "sensor_id": "773869", "limit": 10},
    )
    assert w4.status_code == 200
    assert w4.json()["data"]["count"] == 2
    assert w4.json()["data"]["records"][0]["observed_at_utc"].endswith("+00:00")

    # Workflow 5 — Knowledge search request (real Qdrant + BM25 citations)
    w5 = client.post(
        "/api/v1/knowledge/search",
        headers=hdr,
        json={"query": "NHAI road safety audit manual speed calming", "top_k": 3},
    )
    assert w5.status_code == 200
    w5_data = w5.json()["data"]
    assert w5_data["total_hits"] >= 1
    assert len(w5_data["citations"]) >= 1

    # Workflow 6 — AI safety question with citations + DB conversation/tool audit (C43)
    app_inst.state.orchestrator = RoadguardOrchestrator(provider=_DeterministicIntegrationLLM(fail=False))
    w6 = client.post(
        "/api/v1/ai/chat",
        headers=hdr,
        json={"message": "Find road-safety guidance on speeding penalties under the Motor Vehicles Act"},
    )
    assert w6.status_code == 200
    w6_data = w6.json()["data"]
    session_id = w6_data["session_id"]
    assert len(w6_data["citations"]) >= 1
    assert "search_safety_guidelines" in w6_data["tools_selected"]
    assert w6_data["response_validation"]["valid"] is True

    # Provider failure control check on /ai/chat -> 503
    app_inst.state.orchestrator = RoadguardOrchestrator(provider=_DeterministicIntegrationLLM(fail=True))
    w6_err = client.post(
        "/api/v1/ai/chat",
        headers=hdr,
        json={"message": "Give safety advice", "session_id": session_id},
    )
    assert w6_err.status_code == 503
    assert w6_err.json()["error"]["code"] == "SERVICE_UNAVAILABLE"

    # Workflow 7 — Scenario comparison (real baseline vs modified Group A predictions)
    w7 = client.post(
        "/api/v1/scenarios/simulate",
        headers=hdr,
        json={
            "scenario_type": "increased_rainfall",
            "domain": "accident_risk",
            "model_id": "logistic_regression",
            "baseline_input": BASELINE_RISK_12,
            "include_explanation": True,
            "include_knowledge": True,
            "knowledge_top_k": 2,
        },
    )
    assert w7.status_code == 200
    w7_data = w7.json()["data"]
    assert w7_data["is_hypothetical"] is True
    assert len(w7_data["feature_changes"]) >= 1
    assert w7_data["baseline_explanation"] is not None
    assert w7_data["scenario_explanation"] is not None

    # Workflow 8 — Report generation (validated schema + citations + Markdown)
    w8 = client.post(
        "/api/v1/reports/generate",
        headers=hdr,
        json={
            "report_type": "scenario_comparison",
            "scenario_request": {
                "scenario_type": "increased_rainfall",
                "domain": "accident_risk",
                "model_id": "logistic_regression",
                "baseline_input": BASELINE_RISK_12,
                "include_explanation": True,
                "include_knowledge": True,
                "knowledge_top_k": 2,
            },
            "include_markdown": True,
            "strict_validation": True,
        },
    )
    assert w8.status_code == 200
    w8_data = w8.json()["data"]
    assert w8_data["validation"]["valid"] is True
    assert w8_data["markdown"] and "Counterfactual Scenario Comparison" in w8_data["markdown"]

    # Verify lossless C41 explanation & C43 conversation/tool DB persistence
    mgr = DatabaseManager(database_url=db_url)
    try:
        with mgr.session_scope() as db:
            joined = get_prediction_with_explanations(db, exp_pred_id)
            assert joined is not None
            assert len(joined["explanations"]) == 1
            assert joined["explanations"][0]["explanation_id"] == exp_id
            exp_meta = joined["explanations"][0]["metadata"]
            assert exp_meta.get("target_variable")
            assert exp_meta.get("contribution_direction_semantics")
            assert exp_meta.get("timestamp")
            assert exp_meta.get("prediction_output_reference")

            exps = query_explanations(db, prediction_id=exp_pred_id)
            assert len(exps) == 1 and exps[0]["is_causal"] is False

            audit = query_conversation_audit(db, session_id)
            assert audit is not None
            assert audit["user_id"] == user_id
            assert len(audit["messages"]) == 2
            assert len(audit["tool_logs"]) >= 1
            assert audit["tool_logs"][0]["tool_name"] == "search_safety_guidelines"
            assert audit["tool_logs"][0]["execution_status"] == "OK"
    finally:
        mgr.dispose()
