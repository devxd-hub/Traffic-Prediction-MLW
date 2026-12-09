"""Controlled, Non-Mutating Scenario Feature Modification (B34)."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Mapping, Tuple

from backend.app.data.preprocessing import ACCIDENT_PREDICTION_SCHEMA
from backend.app.ml.accident_risk.inference import AccidentRiskRequest, RiskValidationError
from backend.app.ml.traffic.inference import ForecastRequest, ForecastValidationError

from .schemas import (
    FeatureChangeRecord,
    SUPPORTED_SCENARIOS_CATALOG,
    ScenarioDefinition,
    ScenarioValidationError,
)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def apply_scenario_modifications(
    baseline_input: Mapping[str, Any],
    scenario: ScenarioDefinition,
) -> Tuple[Dict[str, Any], List[FeatureChangeRecord], Dict[str, Any]]:
    """Produce a validated deep copy with modified inputs without mutating baseline or historical data."""
    if not isinstance(baseline_input, Mapping):
        raise ScenarioValidationError("baseline_input must be a mapping.")

    original = copy.deepcopy(dict(baseline_input))
    modified = copy.deepcopy(dict(baseline_input))
    defaults = dict(SUPPORTED_SCENARIOS_CATALOG[scenario.scenario_type]["default_parameters"])
    params = {**defaults, **dict(scenario.parameters)}
    changes: List[FeatureChangeRecord] = []

    if scenario.domain == "accident_risk":
        # Validate original baseline strictly via A28 AccidentRiskRequest first
        try:
            AccidentRiskRequest.from_mapping(original)
        except RiskValidationError as exc:
            raise ScenarioValidationError(f"Invalid baseline accident_risk input: {exc}") from exc

        ranges = ACCIDENT_PREDICTION_SCHEMA.numerical_ranges
        if scenario.scenario_type == "increased_rainfall":
            target_w = str(params.get("weather", "Rainy"))
            target_rc = str(params.get("road_condition", "Wet"))
            if modified["Weather"] != target_w:
                changes.append(FeatureChangeRecord("Weather", original["Weather"], target_w, "Scenario weather modification"))
                modified["Weather"] = target_w
            if modified["Road_Condition"] != target_rc:
                changes.append(FeatureChangeRecord("Road_Condition", original["Road_Condition"], target_rc, "Wet pavement assumption under rainfall"))
                modified["Road_Condition"] = target_rc
            if "road_light_condition" in params and modified["Road_Light_Condition"] != params["road_light_condition"]:
                changes.append(FeatureChangeRecord("Road_Light_Condition", original["Road_Light_Condition"], params["road_light_condition"], "Visibility adjustment"))
                modified["Road_Light_Condition"] = params["road_light_condition"]

        elif scenario.scenario_type == "increased_traffic_volume":
            d_delta = float(params.get("traffic_density_delta", 1.0))
            v_delta = float(params.get("number_of_vehicles_delta", 2.0))
            if d_delta < 0 or v_delta < 0:
                raise ScenarioValidationError("increased_traffic_volume deltas must be non-negative.")
            d_lo, d_hi = ranges["Traffic_Density"]
            v_lo, v_hi = ranges["Number_of_Vehicles"]
            new_d = round(_clamp(float(original["Traffic_Density"]) + d_delta, d_lo, d_hi), 3)
            new_v = round(_clamp(float(original["Number_of_Vehicles"]) + v_delta, v_lo, v_hi), 3)
            changes.append(FeatureChangeRecord("Traffic_Density", original["Traffic_Density"], new_d, f"+{d_delta} clamped to [{d_lo}, {d_hi}]"))
            changes.append(FeatureChangeRecord("Number_of_Vehicles", original["Number_of_Vehicles"], new_v, f"+{v_delta} clamped to [{v_lo}, {v_hi}]"))
            modified["Traffic_Density"] = new_d
            modified["Number_of_Vehicles"] = new_v

        elif scenario.scenario_type == "reduced_road_speed":
            s_lo, s_hi = ranges["Speed_Limit"]
            if "target_speed_limit" in params:
                new_s = float(params["target_speed_limit"])
            else:
                delta = float(params.get("speed_limit_delta", -20.0))
                if delta >= 0:
                    raise ScenarioValidationError("speed_limit_delta for reduced_road_speed must be < 0.")
                new_s = float(original["Speed_Limit"]) + delta
            new_s = round(_clamp(new_s, s_lo, s_hi), 2)
            changes.append(FeatureChangeRecord("Speed_Limit", original["Speed_Limit"], new_s, f"Speed limit reduced within [{s_lo}, {s_hi}]"))
            modified["Speed_Limit"] = new_s

        elif scenario.scenario_type == "temporary_road_disruption":
            d_lo, d_hi = ranges["Traffic_Density"]
            new_rc = str(params.get("road_condition", "Under Construction"))
            d_delta = float(params.get("traffic_density_delta", 1.0))
            new_d = round(_clamp(float(original["Traffic_Density"]) + d_delta, d_lo, d_hi), 3)
            if original["Road_Condition"] != new_rc:
                changes.append(FeatureChangeRecord("Road_Condition", original["Road_Condition"], new_rc, "Temporary disruption condition"))
                modified["Road_Condition"] = new_rc
            changes.append(FeatureChangeRecord("Traffic_Density", original["Traffic_Density"], new_d, f"+{d_delta} congestion buildup"))
            modified["Traffic_Density"] = new_d

        # Validate modified scenario via strict schema gate + categorical domain enum checks
        try:
            AccidentRiskRequest.from_mapping(modified)
        except RiskValidationError as exc:
            raise ScenarioValidationError(f"Modified scenario failed schema validation: {exc}") from exc

        cat_allowed = ACCIDENT_PREDICTION_SCHEMA.allowed_categories
        for col, allowed_vals in cat_allowed.items():
            if col in modified and str(modified[col]) not in allowed_vals:
                raise ScenarioValidationError(
                    f"Unsupported category value {modified[col]!r} for '{col}'. Allowed: {sorted(allowed_vals)}."
                )

    else:
        # traffic_forecasting domain
        obs = original.get("historical_observations")
        if not isinstance(obs, list) or len(obs) < 12:
            raise ScenarioValidationError(
                "traffic_forecasting baseline_input requires 'historical_observations' with >= 12 continuous 5-min steps."
            )
        horizon = int(original.get("forecast_horizon_minutes", 15))
        if horizon not in (15, 30, 60):
            raise ScenarioValidationError(
                f"Unsupported forecast_horizon_minutes={horizon}. Supported: (15, 30, 60)."
            )
        try:
            ForecastRequest(
                dataset_id=str(original.get("dataset_id", "metr_la")),
                sensor_id=str(original.get("sensor_id", "")),
                forecast_horizon_minutes=horizon,
                historical_observations=obs,
            )
        except ForecastValidationError as exc:
            raise ScenarioValidationError(f"Invalid baseline traffic_forecasting input: {exc}") from exc

        mod_obs = copy.deepcopy(obs)
        orig_speeds = [float(step["traffic_speed"]) for step in mod_obs if step.get("traffic_speed") is not None]
        if not orig_speeds:
            raise ScenarioValidationError("Baseline historical_observations contains zero valid speeds.")

        if scenario.scenario_type == "reduced_road_speed":
            mult = float(params.get("speed_multiplier", 0.80))
            if not (0.10 <= mult < 1.0):
                raise ScenarioValidationError("speed_multiplier for reduced_road_speed must be in [0.10, 1.0).")
            for step in mod_obs:
                if step.get("traffic_speed") is not None and float(step["traffic_speed"]) > 0.0:
                    step["traffic_speed"] = round(max(5.0, float(step["traffic_speed"]) * mult), 3)
            new_speeds = [float(s["traffic_speed"]) for s in mod_obs if s.get("traffic_speed") is not None]
            changes.append(
                FeatureChangeRecord(
                    "historical_observations.traffic_speed",
                    round(sum(orig_speeds) / len(orig_speeds), 3),
                    round(sum(new_speeds) / len(new_speeds), 3),
                    f"Mean speed scaled by {mult:.2f}x across 12-step history window (floored >= 5.0 mph to avoid outage masking).",
                )
            )

        elif scenario.scenario_type == "temporary_road_disruption":
            drop_mph = float(params.get("disruption_drop_mph", 20.0))
            n_steps = int(params.get("disruption_steps", 3))
            if drop_mph <= 0.0 or not (1 <= n_steps <= len(mod_obs)):
                raise ScenarioValidationError("disruption_drop_mph must be > 0 and disruption_steps within history window.")
            before_tail = [float(s["traffic_speed"]) for s in mod_obs[-n_steps:] if s.get("traffic_speed") is not None]
            for step in mod_obs[-n_steps:]:
                if step.get("traffic_speed") is not None and float(step["traffic_speed"]) > 0.0:
                    step["traffic_speed"] = round(max(5.0, float(step["traffic_speed"]) - drop_mph), 3)
            after_tail = [float(s["traffic_speed"]) for s in mod_obs[-n_steps:] if s.get("traffic_speed") is not None]
            changes.append(
                FeatureChangeRecord(
                    f"historical_observations[-{n_steps}:].traffic_speed",
                    round(sum(before_tail) / max(1, len(before_tail)), 3),
                    round(sum(after_tail) / max(1, len(after_tail)), 3),
                    f"Temporary slowdown -{drop_mph:.1f} mph applied to trailing {n_steps} steps.",
                )
            )

        modified["historical_observations"] = mod_obs

    scenario_config = {
        "scenario_type": scenario.scenario_type,
        "domain": scenario.domain,
        "parameters_used": params,
        "is_hypothetical_simulation": True,
        "label": scenario.label or scenario.scenario_type,
    }
    return modified, changes, scenario_config
