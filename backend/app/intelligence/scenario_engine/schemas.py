"""Scenario Definitions & Compatibility Registry (B33)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple


class ScenarioValidationError(ValueError):
    """Raised when a scenario definition, input payload, or modification violates model schema rules."""


class ScenarioUnsupportedError(ValueError):
    """Raised when a scenario or model is incompatible with the target model's input schema."""


# Explicitly maps supported practical scenarios to ONLY the domains whose input schemas accept them
SUPPORTED_SCENARIOS_CATALOG: Dict[str, Dict[str, Any]] = {
    "increased_rainfall": {
        "supported_domains": ("accident_risk",),
        "unsupported_domains": {
            "traffic_forecasting": "Traffic XGBoost/LSTM use historical speed & time features only (no Weather feature)."
        },
        "default_parameters": {"weather": "Rainy", "road_condition": "Wet"},
        "description": "Simulates adverse rainy weather and wet road surface conditions on accident-risk scenario inputs.",
    },
    "increased_traffic_volume": {
        "supported_domains": ("accident_risk",),
        "unsupported_domains": {
            "traffic_forecasting": "METR-LA/PEMS-BAY forecast models track speed (mph) rather than vehicle volume counts."
        },
        "default_parameters": {"traffic_density_delta": 1.0, "number_of_vehicles_delta": 2.0},
        "description": "Increases Traffic_Density (bounded [0, 3]) and Number_of_Vehicles (bounded [1, 50]).",
    },
    "reduced_road_speed": {
        "supported_domains": ("accident_risk", "traffic_forecasting"),
        "unsupported_domains": {},
        "default_parameters": {
            "speed_limit_delta": -20.0,       # for accident_risk Speed_Limit
            "speed_multiplier": 0.80,         # for traffic_forecasting speed window
        },
        "description": "Reduces scenario Speed_Limit (accident_risk) or scales observed highway speeds down (traffic_forecasting).",
    },
    "temporary_road_disruption": {
        "supported_domains": ("traffic_forecasting", "accident_risk"),
        "unsupported_domains": {},
        "default_parameters": {
            "disruption_drop_mph": 20.0,      # for trailing steps of traffic_forecasting window
            "disruption_steps": 3,
            "road_condition": "Under Construction",
            "traffic_density_delta": 1.0,
        },
        "description": "Simulates an acute recent bottleneck drop (traffic_forecasting) or Under Construction congestion (accident_risk).",
    },
}

SUPPORTED_SCENARIO_TYPES: Tuple[str, ...] = tuple(SUPPORTED_SCENARIOS_CATALOG.keys())


@dataclass(frozen=True)
class ScenarioDefinition:
    """Validated user or system specification for a counterfactual scenario run."""

    scenario_type: str
    domain: str  # "accident_risk" | "traffic_forecasting"
    model_id: Optional[str] = None
    parameters: Dict[str, Any] = field(default_factory=dict)
    label: Optional[str] = None

    def __post_init__(self) -> None:
        if self.scenario_type not in SUPPORTED_SCENARIOS_CATALOG:
            raise ScenarioUnsupportedError(
                f"Unsupported scenario_type '{self.scenario_type}'. Supported: {SUPPORTED_SCENARIO_TYPES}."
            )
        if self.domain not in ("accident_risk", "traffic_forecasting"):
            raise ScenarioValidationError(
                f"Unsupported scenario domain '{self.domain}'. Choose 'accident_risk' or 'traffic_forecasting'."
            )
        cat = SUPPORTED_SCENARIOS_CATALOG[self.scenario_type]
        if self.domain not in cat["supported_domains"]:
            reason = cat["unsupported_domains"].get(self.domain, "Domain input schema lacks required features.")
            raise ScenarioUnsupportedError(
                f"Scenario '{self.scenario_type}' is NOT supported for domain '{self.domain}': {reason}"
            )
        if self.domain == "traffic_forecasting" and self.model_id and self.model_id != "xgboost":
            raise ScenarioUnsupportedError(
                f"Traffic scenario simulation only supports inference-ready 'xgboost', not '{self.model_id}'."
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FeatureChangeRecord:
    """Exact audit diff capturing what changed between baseline and hypothetical scenario."""

    feature_name: str
    original_value: Any
    modified_value: Any
    change_note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
