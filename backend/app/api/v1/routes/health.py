"""Health, System Configuration Discovery & Foundation Validation Endpoints (C1, C3, C4)."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.app.core.config import Settings, get_settings
from backend.app.core.monitoring import OperationalMetrics
from backend.app.schemas.common import APIResponse, ResponseMeta
from backend.app.schemas.system import (
    FoundationValidationRequest,
    FoundationValidationResponse,
    HealthCheckData,
    SystemInfoData,
    SystemMetricsData,
)
from backend.app.services.system_health import inspect_system_readiness

router = APIRouter(tags=["System & Health (v1)"])


def _request_settings(request: Request) -> Settings:
    return getattr(request.app.state, "settings", None) or get_settings()


@router.get(
    "/health",
    response_model=APIResponse[HealthCheckData],
    summary="Backend Service Health & Dependency Readiness",
)
def health_check(request: Request) -> APIResponse[HealthCheckData]:
    settings = _request_settings(request)
    startup_ok = bool(getattr(request.app.state, "startup_validated", False))
    health_data = inspect_system_readiness(settings, startup_validated=startup_ok)
    req_id = getattr(request.state, "request_id", None)
    return APIResponse[HealthCheckData](
        success=True,
        status=health_data.overall_status,
        data=health_data,
        message="ROADGUARD backend foundation is operational.",
        meta=ResponseMeta.now(request_id=req_id, api_version="v1"),
    )


@router.get(
    "/system/info",
    response_model=APIResponse[SystemInfoData],
    summary="Redacted Backend Settings & API v1 Endpoint Discovery",
)
def system_info(request: Request) -> APIResponse[SystemInfoData]:
    settings = _request_settings(request)
    prefix = settings.api_v1_prefix
    req_id = getattr(request.state, "request_id", None)
    data = SystemInfoData(
        api_v1_prefix=prefix,
        docs_url=f"{prefix}/docs",
        openapi_url=f"{prefix}/openapi.json",
        available_endpoints=[
            f"{prefix}/health",
            f"{prefix}/system/info",
            f"{prefix}/system/metrics",
            f"{prefix}/system/validate",
            f"{prefix}/auth/register",
            f"{prefix}/auth/login",
            f"{prefix}/auth/me",
            f"{prefix}/auth/logout",
            f"{prefix}/admin/users",
            f"{prefix}/admin/system/audit",
            f"{prefix}/traffic/forecast",
            f"{prefix}/traffic/history",
            f"{prefix}/traffic/sensors",
            f"{prefix}/traffic/window",
            f"{prefix}/risk/predict",
            f"{prefix}/risk/hotspots",
            f"{prefix}/risk/explain",
            f"{prefix}/risk/samples",
            f"{prefix}/anomalies/detect",
            f"{prefix}/anomalies/events",
            f"{prefix}/knowledge/search",
            f"{prefix}/ai/chat",
            f"{prefix}/scenarios/simulate",
            f"{prefix}/reports/generate",
            f"{prefix}/reports",
        ],
        settings=settings.safe_public_dict(),
    )
    return APIResponse[SystemInfoData](
        success=True,
        status="OK",
        data=data,
        message="Public redacted configuration snapshot.",
        meta=ResponseMeta.now(request_id=req_id, api_version="v1"),
    )


@router.post(
    "/system/validate",
    response_model=APIResponse[FoundationValidationResponse],
    summary="Validate ROADGUARD Identifiers, UTC Timestamps & Finite Numeric Bounds",
)
def validate_foundation_payload(
    payload: FoundationValidationRequest,
    request: Request,
) -> APIResponse[FoundationValidationResponse]:
    req_id = getattr(request.state, "request_id", None)
    out = FoundationValidationResponse(
        validated=True,
        sensor_id=payload.sensor_id,
        dataset_id=payload.dataset_id,
        normalized_observed_at_utc=payload.observed_at,
        speed_mph=payload.speed_mph,
        horizon_minutes=payload.horizon_minutes,
    )
    return APIResponse[FoundationValidationResponse](
        success=True,
        status="OK",
        data=out,
        message="Input validated and normalized successfully.",
        meta=ResponseMeta.now(request_id=req_id, api_version="v1"),
    )


@router.get(
    "/system/metrics",
    response_model=APIResponse[SystemMetricsData],
    summary="Operational Readiness, Request Latency & Error Telemetry (C49)",
)
def system_metrics(request: Request) -> APIResponse[SystemMetricsData]:
    settings = _request_settings(request)
    startup_ok = bool(getattr(request.app.state, "startup_validated", False))
    health_data = inspect_system_readiness(settings, startup_validated=startup_ok)
    metrics_tracker = getattr(request.app.state, "metrics", None) or OperationalMetrics()
    snap = metrics_tracker.snapshot()
    req_id = getattr(request.state, "request_id", None)
    data = SystemMetricsData(
        overall_status=health_data.overall_status,
        components=health_data.components,
        **snap,
    )
    return APIResponse[SystemMetricsData](
        success=True,
        status=health_data.overall_status,
        data=data,
        message="Operational monitoring telemetry snapshot.",
        meta=ResponseMeta.now(request_id=req_id, api_version="v1"),
    )
