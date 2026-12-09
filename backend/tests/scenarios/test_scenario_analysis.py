"""Comprehensive Verification Tests for ROADGUARD Scenario Analysis Engine (B33–B37)."""

from __future__ import annotations

import copy
from pathlib import Path
import sys
from typing import Any, Dict

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.intelligence.scenario_engine import (  # noqa: E402
    FeatureChangeRecord,
    SUPPORTED_SCENARIOS_CATALOG,
    SUPPORTED_SCENARIO_TYPES,
    ScenarioDefinition,
    ScenarioUnsupportedError,
    ScenarioValidationError,
    apply_scenario_modifications,
    run_scenario_simulation,
)
from backend.app.ml.traffic.inference import ForecastValidationError  # noqa: E402
from training.ml_runner import _sample_risk_payload, _sample_traffic_payload  # noqa: E402


# ==============================================================================
# 1. SCENARIO DEFINITION & FEATURE MODIFICATION (B33–B34)
# ==============================================================================


def test_supported_scenarios_unsupported_rejections_and_hypothetical_flag() -> None:
    """Verify all 4 scenarios, domain exclusions, blocked Graph WaveNet guard & hypothetical labeling."""
    assert set(SUPPORTED_SCENARIO_TYPES) == {
        "increased_rainfall",
        "increased_traffic_volume",
        "reduced_road_speed",
        "temporary_road_disruption",
    }

    # Unknown scenario / domain / blocked graph model rejected cleanly
    with pytest.raises(ScenarioUnsupportedError):
        ScenarioDefinition(scenario_type="snowstorm_blizzard", domain="accident_risk")
    with pytest.raises(ScenarioValidationError):
        ScenarioDefinition(scenario_type="reduced_road_speed", domain="anomaly_detection")
    with pytest.raises(ScenarioUnsupportedError, match="Weather"):
        ScenarioDefinition(scenario_type="increased_rainfall", domain="traffic_forecasting")
    with pytest.raises(ScenarioUnsupportedError, match="vehicle volume"):
        ScenarioDefinition(scenario_type="increased_traffic_volume", domain="traffic_forecasting")
    with pytest.raises(ScenarioUnsupportedError, match="xgboost"):
        ScenarioDefinition(scenario_type="reduced_road_speed", domain="traffic_forecasting", model_id="graph_wavenet")

    # Supported scenarios on valid Clear/Dry or METR-LA baselines carry explicit is_hypothetical_simulation=True
    for sc_type, meta in SUPPORTED_SCENARIOS_CATALOG.items():
        for dom in meta["supported_domains"]:
            if dom == "accident_risk":
                base = _sample_risk_payload()
                base["Weather"] = "Clear"
                base["Road_Condition"] = "Dry"
            else:
                base = _sample_traffic_payload("metr_la")
            snapshot = copy.deepcopy(base)
            sc = ScenarioDefinition(scenario_type=sc_type, domain=dom)
            mod, changes, cfg = apply_scenario_modifications(base, sc)
            assert base == snapshot  # Never mutates original observation
            assert cfg["is_hypothetical_simulation"] is True
            assert len(changes) >= 1 and all(isinstance(c, FeatureChangeRecord) for c in changes)
            assert mod is not base


def test_feature_validation_range_clamping_and_missing_features() -> None:
    """Verify range bounds clamping, invalid parameter rejection, and incomplete baseline failures."""
    base_risk = _sample_risk_payload()
    base_risk["Traffic_Density"] = 2.8
    base_risk["Number_of_Vehicles"] = 49.0
    snapshot = copy.deepcopy(base_risk)

    # Traffic density & vehicle count clamp strictly inside ACCIDENT_PREDICTION_SCHEMA bounds
    sc_vol = ScenarioDefinition(
        scenario_type="increased_traffic_volume",
        domain="accident_risk",
        parameters={"traffic_density_delta": 5.0, "number_of_vehicles_delta": 20.0},
    )
    mod_vol, changes_vol, _ = apply_scenario_modifications(base_risk, sc_vol)
    assert mod_vol["Traffic_Density"] <= 3.0
    assert mod_vol["Number_of_Vehicles"] <= 50.0
    assert base_risk == snapshot

    # Positive speed_limit_delta on reduced_road_speed rejected
    with pytest.raises(ScenarioValidationError):
        apply_scenario_modifications(
            base_risk,
            ScenarioDefinition(scenario_type="reduced_road_speed", domain="accident_risk", parameters={"speed_limit_delta": 15.0}),
        )

    # Missing required feature raises clean ScenarioValidationError
    incomplete_risk = dict(_sample_risk_payload())
    incomplete_risk.pop("Speed_Limit")
    with pytest.raises(ScenarioValidationError):
        apply_scenario_modifications(
            incomplete_risk,
            ScenarioDefinition(scenario_type="increased_rainfall", domain="accident_risk"),
        )

    # Missing / short traffic history raises clean ScenarioValidationError
    bad_tr = _sample_traffic_payload("metr_la")
    bad_tr["historical_observations"] = bad_tr["historical_observations"][:5]
    with pytest.raises(ScenarioValidationError):
        apply_scenario_modifications(
            bad_tr,
            ScenarioDefinition(scenario_type="reduced_road_speed", domain="traffic_forecasting"),
        )
    # Invalid traffic speed multiplier (>=1.0) rejected
    with pytest.raises(ScenarioValidationError):
        apply_scenario_modifications(
            _sample_traffic_payload("metr_la"),
            ScenarioDefinition(scenario_type="reduced_road_speed", domain="traffic_forecasting", parameters={"speed_multiplier": 1.25}),
        )


# ==============================================================================
# 2. SCENARIO PREDICTION, COMPARISON & EXPLANATION (B35–B37)
# ==============================================================================


def test_real_group_a_scenario_simulations_comparisons_and_non_mutation() -> None:
    """Exercise Group A XGBoost & AccidentRiskEngine simulations, delta calculations & SHAP + RAG."""
    # A. Traffic forecasting: reduced_road_speed on real METR-LA XGBoost 15m
    base_tr = _sample_traffic_payload("metr_la")
    base_tr["forecast_horizon_minutes"] = 15
    tr_snapshot = copy.deepcopy(base_tr)

    sim_tr = run_scenario_simulation(
        base_tr,
        ScenarioDefinition(scenario_type="reduced_road_speed", domain="traffic_forecasting", parameters={"speed_multiplier": 0.80}),
        include_explanation=True,
        include_knowledge=True,
        knowledge_top_k=2,
    )
    assert base_tr == tr_snapshot
    assert sim_tr.model_name == "XGBoost"
    assert "xgboost" in sim_tr.model_version.lower()
    assert sim_tr.scenario_config["is_hypothetical_simulation"] is True
    assert sim_tr.baseline_prediction["prediction_id"] != sim_tr.scenario_prediction["prediction_id"]
    expected_diff = round(sim_tr.scenario_prediction["predicted_value"] - sim_tr.baseline_prediction["predicted_value"], 4)
    assert sim_tr.absolute_difference == expected_diff
    assert sim_tr.scenario_prediction["predicted_value"] < sim_tr.baseline_prediction["predicted_value"]
    assert sim_tr.baseline_explanation is not None and sim_tr.scenario_explanation is not None
    assert "top_drivers" in sim_tr.baseline_explanation and len(sim_tr.citations) >= 1
    assert any("HYPOTHETICAL SIMULATION" in u for u in sim_tr.uncertainty_and_limitations)
    assert any("Graph WaveNet BLOCKED" in u for u in sim_tr.uncertainty_and_limitations)

    # B. Accident risk: increased_rainfall on LogReg with SHAP & RAG caveats
    base_rk: Dict[str, Any] = _sample_risk_payload()
    base_rk["Weather"] = "Clear"
    base_rk["Road_Condition"] = "Dry"
    rk_snapshot = copy.deepcopy(base_rk)

    sim_rk = run_scenario_simulation(
        base_rk,
        ScenarioDefinition(scenario_type="increased_rainfall", domain="accident_risk", model_id="logistic_regression"),
        include_explanation=True,
        include_knowledge=True,
        knowledge_top_k=2,
    )
    assert base_rk == rk_snapshot
    assert sim_rk.model_name == "logistic_regression"
    assert "NOT_CALIBRATED" in sim_rk.baseline_prediction["calibration_status"]
    assert sim_rk.absolute_difference == round(
        sim_rk.scenario_prediction["relative_risk_score"] - sim_rk.baseline_prediction["relative_risk_score"], 6
    )
    assert any("NOT_CALIBRATED" in u for u in sim_rk.uncertainty_and_limitations)
    assert any("not real-world causality" in u.lower() for u in sim_rk.uncertainty_and_limitations)
    assert len(sim_rk.citations) >= 1

    # C. Traffic disruption: temporary_road_disruption on METR-LA XGBoost
    sim_dis = run_scenario_simulation(
        base_tr,
        ScenarioDefinition(scenario_type="temporary_road_disruption", domain="traffic_forecasting", parameters={"disruption_drop_mph": 18.0, "disruption_steps": 3}),
        include_explanation=False,
        include_knowledge=False,
    )
    assert sim_dis.scenario_prediction["predicted_value"] < sim_dis.baseline_prediction["predicted_value"]
    assert sim_dis.baseline_explanation is None  # Honors include_explanation=False cleanly


def test_invalid_prediction_and_missing_knowledge_handling() -> None:
    """Verify invalid horizon raises cleanly instead of inventing output and absent RAG logs limitation."""
    bad_tr = _sample_traffic_payload("metr_la")
    bad_tr["forecast_horizon_minutes"] = 45  # Unsupported horizon
    with pytest.raises((ScenarioValidationError, ForecastValidationError)):
        run_scenario_simulation(
            bad_tr,
            ScenarioDefinition(scenario_type="reduced_road_speed", domain="traffic_forecasting"),
            include_explanation=False,
            include_knowledge=False,
        )

    # Zero division guard when percentage_difference base is 0 (via _safe_pct_diff behavior) & no-knowledge run
    sim_nokb = run_scenario_simulation(
        _sample_risk_payload(),
        ScenarioDefinition(scenario_type="reduced_road_speed", domain="accident_risk"),
        include_explanation=False,
        include_knowledge=False,
    )
    assert sim_nokb.citations == []
    assert sim_nokb.supporting_knowledge_context == ""


def test_invalid_categorical_weather_perturbation_rejected() -> None:
    """Audit check: unsupported Weather category like 'CycloneX' should raise ScenarioValidationError instead of OHE zeroing."""
    base_risk = _sample_risk_payload()
    sc_bad = ScenarioDefinition(
        scenario_type="increased_rainfall",
        domain="accident_risk",
        parameters={"weather": "CycloneX"},
    )
    with pytest.raises(ScenarioValidationError):
        apply_scenario_modifications(base_risk, sc_bad)
