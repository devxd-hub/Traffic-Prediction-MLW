"""Counterfactual Scenario Definition, Feature Modification, Simulation & Explanation (B33–B37)."""

from .modifier import apply_scenario_modifications
from .schemas import (
    FeatureChangeRecord,
    SUPPORTED_SCENARIOS_CATALOG,
    SUPPORTED_SCENARIO_TYPES,
    ScenarioDefinition,
    ScenarioUnsupportedError,
    ScenarioValidationError,
)
from .simulator import ScenarioSimulationResult, run_scenario_simulation

__all__ = [
    "FeatureChangeRecord",
    "SUPPORTED_SCENARIOS_CATALOG",
    "SUPPORTED_SCENARIO_TYPES",
    "ScenarioDefinition",
    "ScenarioSimulationResult",
    "ScenarioUnsupportedError",
    "ScenarioValidationError",
    "apply_scenario_modifications",
    "run_scenario_simulation",
]
