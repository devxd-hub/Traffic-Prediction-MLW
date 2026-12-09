"""Pydantic Schemas for Risk Prediction (C18), Hotspots (C19), Explanation (C20) & Anomalies (C21)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.app.schemas.common import FiniteFloat, SafeIdentifier, UTCTimestamp


class AccidentRiskFeatureInput(BaseModel):
    """Standardized 12-feature scenario contract for Group A Accident Risk models (A28)."""

    model_config = ConfigDict(extra="forbid")

    model_id: Literal["logistic_regression", "random_forest", "xgboost"] = "logistic_regression"
    Weather: str = Field(..., min_length=1, max_length=64)
    Road_Type: str = Field(..., min_length=1, max_length=64)
    Time_of_Day: str = Field(..., min_length=1, max_length=64)
    Traffic_Density: FiniteFloat = Field(..., ge=0.0, le=10.0)
    Speed_Limit: FiniteFloat = Field(..., ge=5.0, le=200.0)
    Number_of_Vehicles: FiniteFloat = Field(..., ge=0.0, le=200.0)
    Driver_Alcohol: FiniteFloat = Field(..., ge=0.0, le=1.0)
    Road_Condition: str = Field(..., min_length=1, max_length=64)
    Vehicle_Type: str = Field(..., min_length=1, max_length=64)
    Driver_Age: FiniteFloat = Field(..., ge=16.0, le=100.0)
    Driver_Experience: FiniteFloat = Field(..., ge=0.0, le=85.0)
    Road_Light_Condition: str = Field(..., min_length=1, max_length=64)
    allow_missing_feature_values: bool = False
    persist: bool = Field(
        default=False,
        description="When true, persist prediction (and explanation for C20) to database via C14/C15 services.",
    )


class RiskPredictionData(BaseModel):
    """Structured Group A AccidentRiskPrediction output explicitly labeled uncalibrated & hypothetical."""

    model_config = ConfigDict(extra="allow")

    prediction_id: str
    relative_risk_score: float
    predicted_class: int
    risk_category: str
    decision_threshold: float
    model_name: str
    model_version: str
    calibration_status: str = "NOT_CALIBRATED"
    is_hypothetical: bool = True
    persisted: bool = False
    warnings: List[str] = Field(default_factory=list)


class RiskHotspotsQuery(BaseModel):
    """Validated WGS84 spatial query parameters for C19 Risk Hotspots API."""

    model_config = ConfigDict(extra="forbid")

    min_lat: Optional[FiniteFloat] = Field(default=None, ge=-90.0, le=90.0)
    min_lon: Optional[FiniteFloat] = Field(default=None, ge=-180.0, le=180.0)
    max_lat: Optional[FiniteFloat] = Field(default=None, ge=-90.0, le=90.0)
    max_lon: Optional[FiniteFloat] = Field(default=None, ge=-180.0, le=180.0)
    latitude: Optional[FiniteFloat] = Field(default=None, ge=-90.0, le=90.0)
    longitude: Optional[FiniteFloat] = Field(default=None, ge=-180.0, le=180.0)
    radius_m: FiniteFloat = Field(default=5000.0, gt=0.0, le=50000.0)
    highway_class: Optional[SafeIdentifier] = None
    include_city_aggregates: bool = False
    limit: int = Field(default=50, ge=1, le=200)

    @model_validator(mode="after")
    def _validate_spatial_mode(self) -> "RiskHotspotsQuery":
        bbox_vals = [self.min_lat, self.min_lon, self.max_lat, self.max_lon]
        has_any_bbox = any(v is not None for v in bbox_vals)
        has_all_bbox = all(v is not None for v in bbox_vals)
        has_point = self.latitude is not None or self.longitude is not None
        has_both_point = self.latitude is not None and self.longitude is not None

        if has_any_bbox and not has_all_bbox:
            raise ValueError("Bounding box requires all four of min_lat, min_lon, max_lat, max_lon.")
        if has_point and not has_both_point:
            raise ValueError("Point radius search requires both latitude and longitude.")
        if not has_all_bbox and not has_both_point:
            raise ValueError("Provide either bounding box (min_lat..max_lon) or center point (latitude, longitude).")
        if has_all_bbox and (self.min_lat > self.max_lat or self.min_lon > self.max_lon):
            raise ValueError("Bounding box requires min_lat <= max_lat and min_lon <= max_lon.")
        return self


class GeoRoadRiskHotspot(BaseModel):
    """Map-ready road segment hotspot distinguishing predicted risk from confirmed accidents."""

    model_config = ConfigDict(extra="forbid")

    road_id: str
    road_name: Optional[str] = None
    highway_class: Optional[str] = None
    region_name: str
    srid: int = 4326
    centroid_lat: float
    centroid_lon: float
    distance_m: Optional[float] = None
    predicted_risk: Optional[Dict[str, Any]] = None
    historical_accident_summary: Optional[Dict[str, Any]] = None
    is_predicted_risk_only: bool = True
    is_confirmed_accident_location: bool = False


class RiskHotspotsData(BaseModel):
    """Structured geographic risk hotspots response payload (C19)."""

    model_config = ConfigDict(extra="forbid")

    srid: int = 4326
    query_mode: Literal["bbox", "radius"]
    total_road_hotspots: int
    hotspots: List[GeoRoadRiskHotspot] = Field(default_factory=list)
    nearby_recorded_accidents: List[Dict[str, Any]] = Field(default_factory=list)
    unmapped_city_aggregates: List[Dict[str, Any]] = Field(default_factory=list)
    coverage_notes: List[str] = Field(default_factory=list)


class RiskExplanationData(BaseModel):
    """Local SHAP explanation paired with risk prediction (C20)."""

    model_config = ConfigDict(extra="allow")

    prediction: Dict[str, Any]
    explanation: Dict[str, Any]
    is_causal: bool = False
    persisted: bool = False


class AnomalyObservationStep(BaseModel):
    """Single speed observation step for Anomaly Detection API."""

    model_config = ConfigDict(extra="forbid")

    timestamp: UTCTimestamp
    traffic_speed: Optional[FiniteFloat] = Field(default=None, ge=0.0, le=200.0)


class AnomalyDetectRequest(BaseModel):
    """Request payload for C21 Anomaly Detection API (Group A A30/A32)."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: Literal["metr_la", "pems_bay"] = "metr_la"
    sensor_id: Optional[SafeIdentifier] = None
    test_index: int = Field(default=0, ge=0)
    observations: Optional[List[AnomalyObservationStep]] = Field(
        default=None,
        min_length=3,
        max_length=24,
        description="Optional custom recent speed window; omit to score held-out split slice at test_index.",
    )
    feature_vector: Optional[List[FiniteFloat]] = Field(
        default=None,
        min_length=8,
        max_length=8,
        description="Optional standardized 8-element anomaly feature vector.",
    )
    include_explanation: bool = True
    persist: bool = False

    @model_validator(mode="after")
    def _validate_one_input_mode(self) -> "AnomalyDetectRequest":
        if self.observations is not None and self.feature_vector is not None:
            raise ValueError("Provide either observations or feature_vector, not both.")
        return self


class AnomalyDetectData(BaseModel):
    """Structured Group A AnomalyEvent & optional SHAP explanation (never CONFIRMED_INCIDENT)."""

    model_config = ConfigDict(extra="forbid")

    event: Dict[str, Any]
    explanation: Optional[Dict[str, Any]] = None
    is_confirmed_incident: bool = False
    persisted: bool = False
    error: Optional[str] = None


class AnomalyEventsQuery(BaseModel):
    """Validated query parameters for stored Anomaly Events lookup."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: Optional[SafeIdentifier] = None
    sensor_id: Optional[SafeIdentifier] = None
    road_id: Optional[SafeIdentifier] = None
    detection_status: Optional[
        Literal["NORMAL", "STATISTICAL_ANOMALY", "POSSIBLE_TRAFFIC_DISRUPTION", "SENSOR_OUTAGE_EXCLUDED"]
    ] = None
    start_utc: Optional[UTCTimestamp] = None
    end_utc: Optional[UTCTimestamp] = None
    limit: int = Field(default=50, ge=1, le=500)

    @model_validator(mode="after")
    def _validate_window(self) -> "AnomalyEventsQuery":
        if self.start_utc and self.end_utc and self.start_utc > self.end_utc:
            raise ValueError("start_utc must be less than or equal to end_utc.")
        return self


class AnomalyEventsListData(BaseModel):
    """Stored anomaly event list payload."""

    model_config = ConfigDict(extra="forbid")

    count: int
    events: List[Dict[str, Any]] = Field(default_factory=list)


class RiskDatasetSample(BaseModel):
    """Genuine non-leaking 12-feature row from accident_risk_prepared.csv."""

    model_config = ConfigDict(extra="forbid")

    record_id: str
    original_row_index: int
    split: str
    features: Dict[str, Any]


class RiskSamplesData(BaseModel):
    """Dataset-backed accident-risk samples plus latest persisted DB scenario prediction."""

    model_config = ConfigDict(extra="forbid")

    source_dataset: str = "datasets/processed/accident_risk/accident_risk_prepared.csv"
    samples: List[RiskDatasetSample] = Field(default_factory=list)
    latest_prediction: Optional[Dict[str, Any]] = None
