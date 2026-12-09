"""Health, System Info & Foundation Validation Schemas (C1, C3, C4)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from .common import FiniteFloat, SafeIdentifier, UTCTimestamp


class ComponentStatus(BaseModel):
    """Non-blocking readiness snapshot for an internal or external dependency."""

    model_config = ConfigDict(extra="forbid")

    name: str
    status: Literal["READY", "DEGRADED", "UNAVAILABLE", "CONFIGURED_NOT_CONNECTED"]
    detail: str
    details: Dict[str, Any] = Field(default_factory=dict)


class HealthCheckData(BaseModel):
    """Payload returned by `GET /api/v1/health`."""

    model_config = ConfigDict(extra="forbid")

    service: str
    version: str
    environment: str
    overall_status: Literal["HEALTHY", "DEGRADED"]
    startup_validated: bool
    components: List[ComponentStatus]
    blocked_upstream_capabilities: List[str] = Field(default_factory=list)


class SystemInfoData(BaseModel):
    """Redacted public configuration and API version discovery payload."""

    model_config = ConfigDict(extra="forbid")

    api_v1_prefix: str
    docs_url: str
    openapi_url: str
    available_endpoints: List[str]
    settings: Dict[str, Any]


class FoundationValidationRequest(BaseModel):
    """Validated test payload exercising identifier, UTC timestamp, and bounded finite numeric checks."""

    model_config = ConfigDict(extra="forbid")

    sensor_id: SafeIdentifier = Field(..., description="Alphanumeric sensor or entity ID.")
    dataset_id: Literal["metr_la", "pems_bay"]
    observed_at: UTCTimestamp = Field(..., description="ISO-8601 timestamp normalized to UTC (+00:00).")
    speed_mph: FiniteFloat = Field(..., ge=0.0, le=200.0)
    horizon_minutes: Literal[15, 30, 60] = 15
    note: Optional[str] = Field(default=None, max_length=250)


class FoundationValidationResponse(BaseModel):
    """Normalized echo response proving UTC timestamp and validated identifier formatting."""

    model_config = ConfigDict(extra="forbid")

    validated: bool = True
    sensor_id: str
    dataset_id: str
    normalized_observed_at_utc: str
    speed_mph: float
    horizon_minutes: int


class SystemMetricsData(BaseModel):
    """Operational telemetry snapshot combining readiness + latency/error counters (C49)."""

    model_config = ConfigDict(extra="forbid")

    overall_status: Literal["HEALTHY", "DEGRADED"]
    components: List[ComponentStatus]
    started_at_utc: str
    uptime_seconds: float
    total_requests: int
    requests_2xx: int
    requests_4xx: int
    requests_5xx: int
    avg_latency_ms: float
    max_latency_ms: float
    routes: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
