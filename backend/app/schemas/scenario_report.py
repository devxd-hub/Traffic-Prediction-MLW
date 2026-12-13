"""Pydantic Schemas for Scenario Simulation (C24) & Report Generation (C25)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.app.schemas.common import SafeIdentifier


class ScenarioSimulateRequest(BaseModel):
    """Request payload for C24 Scenario API (B33–B37)."""

    model_config = ConfigDict(extra="forbid")

    scenario_type: Literal[
        "increased_rainfall",
        "increased_traffic_volume",
        "reduced_road_speed",
        "temporary_road_disruption",
    ]
    domain: Literal["accident_risk", "traffic_forecasting"]
    model_id: Optional[SafeIdentifier] = None
    parameters: Dict[str, Any] = Field(default_factory=dict)
    label: Optional[str] = Field(default=None, max_length=128)
    baseline_input: Dict[str, Any] = Field(
        ...,
        description="Baseline 12-feature dict (accident_risk) or {dataset_id, sensor_id, forecast_horizon_minutes, historical_observations} (traffic_forecasting).",
    )
    include_explanation: bool = True
    include_knowledge: bool = True
    knowledge_top_k: int = Field(default=3, ge=1, le=8)


class ScenarioSimulateData(BaseModel):
    """Counterfactual scenario output explicitly marked hypothetical (C24)."""

    model_config = ConfigDict(extra="allow")

    is_hypothetical: bool = True
    scenario_config: Dict[str, Any]
    domain: str
    model_name: str
    model_version: str
    baseline_observation: Dict[str, Any]
    modified_hypothetical_input: Dict[str, Any]
    feature_changes: List[Dict[str, Any]] = Field(default_factory=list)
    baseline_prediction: Dict[str, Any]
    scenario_prediction: Dict[str, Any]
    absolute_difference: float
    percentage_difference: Optional[float] = None
    metric_name: str
    metric_unit: str
    baseline_explanation: Optional[Dict[str, Any]] = None
    scenario_explanation: Optional[Dict[str, Any]] = None
    supporting_knowledge_context: str = ""
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    uncertainty_and_limitations: List[str] = Field(default_factory=list)


class ReportGenerateRequest(BaseModel):
    """Request payload for C25 Report Generation & Validation API (B38–B39)."""

    model_config = ConfigDict(extra="forbid")

    report_type: Literal[
        "traffic_forecasting",
        "accident_risk",
        "anomaly_detection",
        "scenario_comparison",
        "general_road_safety",
    ]
    prediction: Optional[Dict[str, Any]] = None
    anomaly_event: Optional[Dict[str, Any]] = None
    explanation: Optional[Dict[str, Any]] = None
    sensor_metadata: Optional[Dict[str, Any]] = None
    historical_city_context: Optional[Dict[str, Any]] = None
    forecast_request: Optional[Dict[str, Any]] = None
    risk_request: Optional[Dict[str, Any]] = None
    anomaly_request: Optional[Dict[str, Any]] = None
    scenario_request: Optional[ScenarioSimulateRequest] = None
    knowledge_query: Optional[str] = Field(default=None, min_length=2, max_length=1000)
    synthesized_answer: Optional[str] = None
    supporting_knowledge: Optional[str] = None
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    include_markdown: bool = True
    strict_validation: bool = False
    persist: bool = True

    @model_validator(mode="after")
    def _validate_report_inputs(self) -> "ReportGenerateRequest":
        if self.report_type == "traffic_forecasting" and self.prediction is None and self.forecast_request is None:
            raise ValueError("traffic_forecasting report requires either 'prediction' or 'forecast_request'.")
        if self.report_type == "accident_risk" and self.prediction is None and self.risk_request is None:
            raise ValueError("accident_risk report requires either 'prediction' or 'risk_request'.")
        if self.report_type == "anomaly_detection" and self.anomaly_event is None and self.anomaly_request is None:
            raise ValueError("anomaly_detection report requires either 'anomaly_event' or 'anomaly_request'.")
        if self.report_type == "scenario_comparison" and self.scenario_request is None:
            raise ValueError("scenario_comparison report requires 'scenario_request'.")
        if self.report_type == "general_road_safety" and not (self.knowledge_query and self.knowledge_query.strip()):
            raise ValueError("general_road_safety report requires 'knowledge_query'.")
        return self


class ReportGenerateData(BaseModel):
    """Validated and traceable report payload (C25)."""

    model_config = ConfigDict(extra="forbid")

    report: Dict[str, Any]
    markdown: Optional[str] = None
    validation: Dict[str, Any]
    archive_id: Optional[str] = None
    persisted: bool = False


class StoredReportSummary(BaseModel):
    archive_id: str
    report_type: str
    report: Dict[str, Any]
    validation: Dict[str, Any]
    markdown: Optional[str] = None
    created_at_utc: str


class ReportArchiveListData(BaseModel):
    count: int
    reports: List[StoredReportSummary] = Field(default_factory=list)
