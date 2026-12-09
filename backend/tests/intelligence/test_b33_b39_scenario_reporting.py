"""Tests for ROADGUARD Group B B33-B39 Scenario Engine, Report Generation & Validation."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
from typing import Any, Optional, Sequence

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.intelligence.orchestrator import RoadguardOrchestrator  # noqa: E402
from backend.app.intelligence.report_generator import (  # noqa: E402
    GeneratedReport,
    SUPPORTED_REPORT_TYPES,
    generate_accident_risk_report,
    generate_anomaly_report,
    generate_general_knowledge_report,
    generate_scenario_comparison_report,
    generate_traffic_forecast_report,
    validate_generated_report,
)
from backend.app.intelligence.scenario_engine import (  # noqa: E402
    ScenarioDefinition,
    ScenarioUnsupportedError,
    ScenarioValidationError,
    apply_scenario_modifications,
    run_scenario_simulation,
)
from backend.app.llm.provider import (  # noqa: E402
    ChatMessage,
    LLMProvider,
    LLMProviderConfig,
    LLMResponse,
    ToolDeclaration,
)
from backend.app.llm.tools import execute_validated_tool  # noqa: E402
from training.ml_runner import _sample_risk_payload, _sample_traffic_payload  # noqa: E402


class _MockReportLLM(LLMProvider):
    def __init__(self) -> None:
        self._cfg = LLMProviderConfig(provider="gemini", model_name="mock-gemini-3.5-flash-lite", api_key="mock")

    @property
    def config(self) -> LLMProviderConfig:
        return self._cfg

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        system_instruction: Optional[str] = None,
        tools: Optional[Sequence[ToolDeclaration]] = None,
        response_mime_type: Optional[str] = None,
    ) -> LLMResponse:
        return LLMResponse(
            text="Under Section 112 of the Motor Vehicles Act, 1988 [1], speed limits apply on notified roads.",
            tool_calls=[],
            model_name=self._cfg.model_name,
            provider=self._cfg.provider,
        )


def test_scenario_validation_and_non_mutating_feature_modification() -> None:
    # Unsupported scenario on traffic forecasting fails cleanly
    with pytest.raises(ScenarioUnsupportedError, match="increased_rainfall"):
        ScenarioDefinition(scenario_type="increased_rainfall", domain="traffic_forecasting")
    with pytest.raises(ScenarioUnsupportedError, match="graph_wavenet"):
        ScenarioDefinition(scenario_type="reduced_road_speed", domain="traffic_forecasting", model_id="graph_wavenet")

    # Baseline accident risk input preserved untouched (original Clear/Dry untouched)
    base_risk = _sample_risk_payload()
    base_risk["Weather"] = "Clear"
    base_risk["Road_Condition"] = "Dry"
    snapshot = copy.deepcopy(base_risk)

    sc = ScenarioDefinition(scenario_type="increased_rainfall", domain="accident_risk")
    mod, changes, cfg = apply_scenario_modifications(base_risk, sc)
    assert base_risk == snapshot
    assert mod["Weather"] == "Rainy" and mod["Road_Condition"] == "Wet"
    assert cfg["is_hypothetical_simulation"] is True
    assert len(changes) == 2

    # Invalid negative delta raises ScenarioValidationError
    bad_sc = ScenarioDefinition(scenario_type="increased_traffic_volume", domain="accident_risk", parameters={"traffic_density_delta": -1.0})
    with pytest.raises(ScenarioValidationError):
        apply_scenario_modifications(base_risk, bad_sc)


def test_real_ml_scenario_predictions_comparisons_and_explanations() -> None:
    # 1. Accident risk simulation (increased_traffic_volume + LogReg + SHAP + RAG)
    base_risk = _sample_risk_payload()
    base_risk["Traffic_Density"] = 0.0
    base_risk["Number_of_Vehicles"] = 1.0
    sim_risk = run_scenario_simulation(
        base_risk,
        ScenarioDefinition(scenario_type="increased_traffic_volume", domain="accident_risk", model_id="logistic_regression"),
        include_explanation=True,
        include_knowledge=True,
    )
    assert sim_risk.model_name == "logistic_regression"
    assert sim_risk.absolute_difference == round(
        sim_risk.scenario_prediction["relative_risk_score"] - sim_risk.baseline_prediction["relative_risk_score"],
        6,
    )
    assert sim_risk.baseline_explanation is not None and sim_risk.scenario_explanation is not None
    assert len(sim_risk.citations) >= 1
    assert any("HYPOTHETICAL SIMULATION" in u for u in sim_risk.uncertainty_and_limitations)

    # 2. Traffic forecasting simulation (temporary_road_disruption + XGBoost + TreeSHAP)
    base_tr = _sample_traffic_payload("metr_la")
    base_tr["forecast_horizon_minutes"] = 15
    sim_tr = run_scenario_simulation(
        base_tr,
        ScenarioDefinition(scenario_type="temporary_road_disruption", domain="traffic_forecasting", parameters={"disruption_drop_mph": 20.0, "disruption_steps": 3}),
        include_explanation=True,
        include_knowledge=False,
    )
    assert sim_tr.model_name == "XGBoost"
    assert sim_tr.scenario_prediction["predicted_value"] < sim_tr.baseline_prediction["predicted_value"]
    assert sim_tr.absolute_difference < 0.0 and sim_tr.percentage_difference < 0.0
    assert sim_tr.scenario_explanation is not None


def test_report_generation_all_types_and_strict_report_validation() -> None:
    assert len(SUPPORTED_REPORT_TYPES) == 5

    # 1. Real Traffic Forecast Report
    tr_tool = execute_validated_tool("get_traffic_forecast", {"dataset_id": "metr_la", "model": "xgboost", "horizon_minutes": 15, "test_index": 0})
    r_tr = generate_traffic_forecast_report(tr_tool["data"])
    assert validate_generated_report(r_tr).valid is True
    assert "UNAVAILABLE" in r_tr.to_markdown()  # road geometry & optional missing explanation marked UNAVAILABLE cleanly
    assert json.loads(r_tr.to_json())["report_type"] == "traffic_forecasting"

    # 2. Real Accident Risk Report
    rk_tool = execute_validated_tool("get_risk_explanation", _sample_risk_payload())
    r_rk = generate_accident_risk_report(rk_tool["data"]["prediction"], explanation=rk_tool["data"]["explanation"])
    assert validate_generated_report(r_rk).valid is True

    # 3. Anomaly Report
    r_an = generate_anomaly_report({
        "event_id": "ev-001",
        "dataset_id": "metr_la",
        "sensor_id": "773869",
        "road_segment_id": None,
        "model_name": "isolation_forest",
        "model_version": "A30.1.0-isolation_forest",
        "anomaly_score": 0.6919,
        "detection_threshold": 0.6203,
        "detection_status": "STATISTICAL_ANOMALY",
        "traffic_observation": {"traffic_speed_mph": 39.2},
    })
    assert validate_generated_report(r_an).valid is True

    # 4. Scenario Comparison Report
    sim = run_scenario_simulation(
        _sample_risk_payload(),
        ScenarioDefinition(scenario_type="reduced_road_speed", domain="accident_risk"),
        include_explanation=False,
        include_knowledge=False,
    )
    r_sc = generate_scenario_comparison_report(sim)
    assert validate_generated_report(r_sc).valid is True

    # 5. End-to-End Mocked RAG -> LLM -> Report Validation
    orch = RoadguardOrchestrator(provider=_MockReportLLM())
    res = orch.handle_query("Find road-safety guidance about speeding.")
    assert res.status == "OK"
    r_gen = generate_general_knowledge_report(
        "Find road-safety guidance about speeding.",
        synthesized_answer=res.answer_text,
        supporting_knowledge=res.aggregated_context.retrieved_context_text,
        citations=res.citations,
        llm_model_name=res.model_name,
    )
    assert validate_generated_report(r_gen).valid is True

    # Invalid Report Conditions: Missing model_version / prediction_id / dangling [9] / missing citations
    bad_rep = GeneratedReport(
        report_id="bad-1",
        report_type="traffic_forecasting",
        title="Broken",
        generated_at_utc="2026-12-08T00:00:00Z",
        model_name="XGBoost",
        model_version=None,
        prediction_identifier=None,
        sections={"overview": "Bad ref [9]."},
        citations=[],
    )
    val_bad = validate_generated_report(bad_rep)
    assert val_bad.valid is False
    codes = {i.code for i in val_bad.issues}
    assert {"missing_sections", "missing_model_version", "missing_prediction_id", "dangling_citation_reference"}.issubset(codes)
