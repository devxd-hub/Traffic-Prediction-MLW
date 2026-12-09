"""Structured AI Report Generation & Validation (B38–B39)."""

from .generator import (
    GeneratedReport,
    SUPPORTED_REPORT_TYPES,
    generate_accident_risk_report,
    generate_anomaly_report,
    generate_general_knowledge_report,
    generate_scenario_comparison_report,
    generate_traffic_forecast_report,
)
from .validator import (
    ReportValidationIssue,
    ReportValidationResult,
    validate_generated_report,
)

__all__ = [
    "GeneratedReport",
    "ReportValidationIssue",
    "ReportValidationResult",
    "SUPPORTED_REPORT_TYPES",
    "generate_accident_risk_report",
    "generate_anomaly_report",
    "generate_general_knowledge_report",
    "generate_scenario_comparison_report",
    "generate_traffic_forecast_report",
    "validate_generated_report",
]
