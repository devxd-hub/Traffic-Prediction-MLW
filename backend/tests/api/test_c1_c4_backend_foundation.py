"""Tests for ROADGUARD Milestone C.1 Backend Foundation (C1–C4)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import Settings, get_settings, reset_settings_cache  # noqa: E402
from backend.app.main import app as default_app, create_app  # noqa: E402


# ==============================================================================
# 1. C2 — CONFIGURATION & SECRET REDACTION TESTS
# ==============================================================================


def test_settings_env_parsing_validation_and_secret_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify env loading, CORS JSON/CSV parsing, cross-field constraints & secret masking."""
    reset_settings_cache()
    monkeypatch.setenv("ROADGUARD_ENV", "staging")
    monkeypatch.setenv("ROADGUARD_PORT", "8085")
    monkeypatch.setenv("ROADGUARD_CORS_ORIGINS", '["https://roadguard.example.com", "http://localhost:3000"]')
    monkeypatch.setenv("ROADGUARD_DATABASE_URL", "postgresql+psycopg2://rg_user:SuperSecretPass99@db.local:5432/rg")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyFAKE_SECRET_KEY_VALUE")
    monkeypatch.setenv("ROADGUARD_API_ACCESS_KEY", "rg-api-secret-xyz")
    monkeypatch.setenv("ROADGUARD_API_KEY_HEADER_ENABLED", "true")

    s = get_settings()
    assert s.app_env == "staging"
    assert s.port == 8085
    assert s.cors_origins == ["https://roadguard.example.com", "http://localhost:3000"]
    assert "SuperSecretPass99" not in str(s.safe_public_dict())
    assert "AIzaSyFAKE" not in repr(s) and "AIzaSyFAKE" not in str(s.safe_public_dict())
    assert "rg-api-secret-xyz" not in repr(s) and "rg-api-secret-xyz" not in str(s.safe_public_dict())
    assert s.safe_public_dict()["llm_credentials_configured"] is True
    reset_settings_cache()

    # Cross-field validation rejections
    with pytest.raises(ValidationError, match="Wildcard CORS"):
        Settings(app_env="production", cors_origins=["*"])
    with pytest.raises(ValidationError, match="qdrant_url"):
        Settings(vector_db_mode="http", qdrant_url=None)
    with pytest.raises(ValidationError, match="api_access_key"):
        Settings(api_key_header_enabled=True, api_access_key=None)
    with pytest.raises(ValidationError, match="api_v1_prefix"):
        Settings(api_v1_prefix="v1")


# ==============================================================================
# 2. C1 — STARTUP / SHUTDOWN LIFECYCLE & RESILIENCE WITHOUT EXTERNAL SERVICES
# ==============================================================================


def test_app_startup_shutdown_and_health_without_external_services(tmp_path: Path) -> None:
    """Verify FastAPI boots cleanly offline even when optional ML/Qdrant/LLM/DB endpoints are absent."""
    isolated = Settings(
        app_env="test",
        gemini_api_key=None,
        qdrant_path=tmp_path / "missing_qdrant",
        models_dir=tmp_path / "missing_models",
        traffic_models_dir=tmp_path / "missing_models" / "traffic",
        risk_models_dir=tmp_path / "missing_models" / "risk",
        anomaly_models_dir=tmp_path / "missing_models" / "anomaly",
        startup_strict_artifacts=False,
    )
    isolated_app = create_app(isolated)
    assert isolated_app.state.startup_validated is False

    with TestClient(isolated_app) as client:
        assert isolated_app.state.startup_validated is True
        resp = client.get("/api/v1/health", headers={"X-Request-ID": "req-health-1"})
        assert resp.status_code == 200
        assert resp.headers["X-Request-ID"] == "req-health-1"
        assert resp.headers["X-API-Version"] == "v1"

        body = resp.json()
        assert body["success"] is True
        assert body["meta"]["api_version"] == "v1"
        assert body["meta"]["request_id"] == "req-health-1"
        assert body["data"]["overall_status"] == "DEGRADED"
        assert body["data"]["startup_validated"] is True
        comp_map = {c["name"]: c["status"] for c in body["data"]["components"]}
        assert comp_map["llm_provider"] == "CONFIGURED_NOT_CONNECTED"
        assert comp_map["database"] == "CONFIGURED_NOT_CONNECTED"
        assert comp_map["knowledge_vector_db"] == "UNAVAILABLE"

    assert isolated_app.state.startup_validated is False

    # Strict artifact enforcement fails fast when configured
    strict_settings = Settings(
        app_env="test",
        qdrant_path=tmp_path / "missing_qdrant",
        traffic_models_dir=tmp_path / "missing_traffic",
        startup_strict_artifacts=True,
    )
    with pytest.raises(RuntimeError, match="Strict startup artifact check failed"):
        with TestClient(create_app(strict_settings)):
            pass


# ==============================================================================
# 3. C3 — API VERSIONING & LIVE WORKSPACE HEALTH / INFO TESTS
# ==============================================================================


def test_default_app_health_system_info_and_versioned_openapi() -> None:
    """Verify default ROADGUARD app mounts clean /api/v1 health, info & OpenAPI docs with real artifacts."""
    with TestClient(default_app) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert r_root.json()["api_v1_prefix"] == "/api/v1"

        r_health = client.get("/api/v1/health")
        assert r_health.status_code == 200
        h_data = r_health.json()["data"]
        assert h_data["overall_status"] == "HEALTHY"
        comp_map = {c["name"]: c["status"] for c in h_data["components"]}
        assert comp_map["group_a_ml_artifacts"] == "READY"
        assert comp_map["knowledge_vector_db"] == "READY"

        r_info = client.get("/api/v1/system/info")
        assert r_info.status_code == 200
        info_data = r_info.json()["data"]
        assert info_data["api_v1_prefix"] == "/api/v1"
        assert "gemini_api_key" not in info_data["settings"]

        r_openapi = client.get("/api/v1/openapi.json")
        assert r_openapi.status_code == 200
        paths = r_openapi.json()["paths"]
        assert "/api/v1/health" in paths and "/api/v1/system/info" in paths and "/api/v1/system/validate" in paths

        r_docs = client.get("/api/v1/docs")
        assert r_docs.status_code == 200

        # Unversioned route returns structured ErrorResponse JSON 404
        r_404 = client.get("/health")
        assert r_404.status_code == 404
        err_body = r_404.json()
        assert err_body["success"] is False and err_body["error"]["code"] == "HTTP_404"


# ==============================================================================
# 4. C4 — PYDANTIC REQUEST & RESPONSE SCHEMA VALIDATION TESTS
# ==============================================================================


def test_request_and_response_schema_validation_identifiers_timestamps_numbers() -> None:
    """Verify valid UTC normalization and predictable 422 ErrorResponse on invalid identifiers/timestamps/numbers."""
    with TestClient(default_app) as client:
        # 1. Valid request converts IST (+05:30) timestamp strictly to UTC (+00:00)
        ok_payload = {
            "sensor_id": "773869",
            "dataset_id": "metr_la",
            "observed_at": "2026-12-08T15:30:00+05:30",
            "speed_mph": 61.5,
            "horizon_minutes": 15,
        }
        r_ok = client.post("/api/v1/system/validate", json=ok_payload)
        assert r_ok.status_code == 200
        body_ok = r_ok.json()
        assert body_ok["success"] is True
        assert body_ok["data"]["normalized_observed_at_utc"] == "2026-12-08T10:00:00+00:00"
        assert datetime.fromisoformat(body_ok["meta"]["timestamp_utc"]).tzinfo is not None

        # 2. Invalid identifiers, timestamps, horizons, finite/range bounds & unknown keys return 422 ErrorResponse
        invalid_cases = [
            {**ok_payload, "sensor_id": "../etc/passwd"},
            {**ok_payload, "sensor_id": "   "},
            {**ok_payload, "observed_at": "not-a-timestamp"},
            {**ok_payload, "speed_mph": -5.0},
            {**ok_payload, "speed_mph": True},
            {**ok_payload, "horizon_minutes": 45},
            {**ok_payload, "unexpected_extra": "blocked"},
        ]
        for bad in invalid_cases:
            r_bad = client.post("/api/v1/system/validate", json=bad)
            assert r_bad.status_code == 422
            eb = r_bad.json()
            assert eb["success"] is False
            assert eb["error"]["code"] == "VALIDATION_ERROR"
            assert eb["error"]["status_code"] == 422
            assert len(eb["error"]["details"]) >= 1
