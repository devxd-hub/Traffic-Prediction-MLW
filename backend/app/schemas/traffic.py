"""Pydantic Request & Response Schemas for Traffic Forecast (C16) & Traffic History (C17)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.app.schemas.common import FiniteFloat, SafeIdentifier, UTCTimestamp


class TrafficObservationStep(BaseModel):
    """Single 5-minute traffic speed observation step."""

    model_config = ConfigDict(extra="forbid")

    timestamp: UTCTimestamp
    traffic_speed: Optional[FiniteFloat] = Field(
        default=None,
        ge=0.0,
        le=200.0,
        description="Observed traffic speed in mph (None represents missing telemetry).",
    )


class TrafficForecastRequest(BaseModel):
    """Request payload for C16 Traffic Forecast API."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: Literal["metr_la", "pems_bay"] = "metr_la"
    model: SafeIdentifier = Field(
        default="xgboost",
        description="Forecasting model ('xgboost' primary; blocked graph models return structured unavailable error).",
    )
    horizon_minutes: Literal[15, 30, 60] = 15
    sensor_id: Optional[SafeIdentifier] = Field(
        default=None,
        description="Verified sensor identifier (e.g. '773869' for metr_la, '400001' for pems_bay).",
    )
    test_index: int = Field(
        default=0,
        ge=0,
        description="Aligned held-out test index used when historical_observations is omitted.",
    )
    historical_observations: Optional[List[TrafficObservationStep]] = Field(
        default=None,
        min_length=12,
        max_length=12,
        description="Optional 12 continuous 5-minute {timestamp, traffic_speed} steps.",
    )
    persist: bool = Field(
        default=False,
        description="When true, persist prediction to database predictions table via C14 service.",
    )


class TrafficForecastData(BaseModel):
    """Structured Group A TrafficForecastPrediction response payload."""

    model_config = ConfigDict(extra="allow")

    prediction_id: str
    dataset_id: str
    sensor_id: str
    road_id: Optional[str] = None
    model_name: str
    model_version: str
    forecast_horizon_minutes: int
    predicted_value: float
    target_unit: str
    prediction_timestamp: str
    forecast_timestamp: Optional[str] = None
    prediction_status: str = "OK"
    persisted: bool = False
    warnings: List[str] = Field(default_factory=list)


class TrafficHistoryRecord(BaseModel):
    """Single stored telemetry observation record (C11/C17)."""

    model_config = ConfigDict(extra="forbid")

    observation_id: int
    dataset_id: str
    sensor_id: str
    road_id: Optional[str] = None
    observed_at_utc: str
    traffic_speed_mph: Optional[float] = None
    measurement_unit: str = "mph"
    source_name: str
    is_outage_zero: bool = False
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    srid: int = 4326
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TrafficHistoryQuery(BaseModel):
    """Validated query parameters for C17 Traffic History API."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: Optional[SafeIdentifier] = None
    sensor_id: Optional[SafeIdentifier] = None
    road_id: Optional[SafeIdentifier] = None
    start_utc: Optional[UTCTimestamp] = None
    end_utc: Optional[UTCTimestamp] = None
    limit: int = Field(default=100, ge=1, le=500)

    @model_validator(mode="after")
    def _validate_time_window(self) -> "TrafficHistoryQuery":
        if self.start_utc and self.end_utc and self.start_utc > self.end_utc:
            raise ValueError("start_utc must be less than or equal to end_utc.")
        return self


class TrafficHistoryData(BaseModel):
    """Paginated/bounded telemetry history payload."""

    model_config = ConfigDict(extra="forbid")

    count: int
    filters: Dict[str, Any] = Field(default_factory=dict)
    records: List[TrafficHistoryRecord] = Field(default_factory=list)
    coverage_notes: List[str] = Field(default_factory=list)


class TrafficSensorSummary(BaseModel):
    """Verified traffic sensor inventory row (road_id / coordinates preserved honestly as None)."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    sensor_id: str
    sensor_index: int
    observation_count: int
    zero_reading_pct: float
    min_speed_mph: Optional[float] = None
    max_speed_mph: Optional[float] = None
    mean_speed_nonzero_mph: Optional[float] = None
    road_id: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    metadata_status: str


class TrafficSensorsListData(BaseModel):
    """Verified sensor catalog returned by GET /api/v1/traffic/sensors."""

    model_config = ConfigDict(extra="forbid")

    count: int
    dataset_filter: Optional[str] = None
    geocoded_count: int = 0
    sensors: List[TrafficSensorSummary] = Field(default_factory=list)


class TrafficWindowData(BaseModel):
    """Real contiguous 12-step 5-min observation sequence extracted from supplied test splits."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    sensor_id: str
    road_id: Optional[str] = None
    test_index: int
    data_source: str
    measurement_unit: str = "mph"
    steps: List[TrafficObservationStep] = Field(default_factory=list)
