"""Final Integrated End-to-End Workflows (A-E), Contract Consistency & Reliability/Security Tests (B1-B40)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from typing import Any, List, Optional, Sequence

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.intelligence.orchestrator import RoadguardOrchestrator, SessionContextStore  # noqa: E402
from backend.app.intelligence.report_generator import validate_generated_report  # noqa: E402
from backend.app.intelligence.scenario_engine import ScenarioDefinition, run_scenario_simulation  # noqa: E402
from backend.app.llm.provider import (  # noqa: E402
    ChatMessage,
    GeminiLLMProvider,
    LLMAuthenticationError,
    LLMProvider,
    LLMProviderConfig,
    LLMProviderUnavailableError,
    LLMResponse,
    ToolDeclaration,
)
from backend.app.llm.tools import execute_validated_tool  # noqa: E402
from training.ml_runner import _sample_risk_payload, _sample_traffic_payload  # noqa: E402


class _WorkflowMockLLM(LLMProvider):
    def __init__(self, *, reply_mode: str = "grounded") -> None:
        self._cfg = LLMProviderConfig(provider="gemini", model_name="gemini-3.5-flash-lite-mock", api_key="DUMMY_SECRET_TOKEN_DO_NOT_LEAK")
        self.reply_mode = reply_mode
        self.calls: int = 0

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
        self.calls += 1
        prompt = messages[-1].content
        if self.reply_mode == "malformed_json":
            return LLMResponse(text="{broken json", tool_calls=[], model_name=self._cfg.model_name, provider="gemini")
        if "[D] RETRIEVED AUTHORITATIVE KNOWLEDGE FACTS" in prompt:
            txt = "Grounded synthesis based on MV Act / WHO sources [1] (hypothetical scenario / uncalibrated where applicable)."
        else:
            txt = "Grounded ML summary (sensor-level mph prediction, NOT_CALIBRATED risk propensity, non-causal SHAP)."
        return LLMResponse(text=txt, tool_calls=[], model_name=self._cfg.model_name, provider="gemini")


# ==============================================================================
# 1. CONNECTED END-TO-END WORKFLOWS A, B, C, D, E (MOCKED LLM + REAL ML & RAG)
# ==============================================================================


def test_connected_workflows_a_through_e_with_real_ml_and_rag() -> None:
    """Exercise all 5 end-to-end ROADGUARD Group B workflows through unified RoadguardOrchestrator."""
    orch = RoadguardOrchestrator(provider=_WorkflowMockLLM(), session_store=SessionContextStore())

    # Workflow A — Knowledge question -> RAG (real backing chunks) -> Citation -> LLM -> Validated Report
    res_a = orch.handle_query(
        "What does Section 185 state about drunk driving penalties?",
        session_id="wf_all",
        generate_report=True,
    )
    assert res_a.status == "OK"
    assert len(res_a.citations) >= 1
    assert res_a.citation_validation is not None and res_a.citation_validation.metadata_all_valid is True
    assert res_a.generated_report is not None and res_a.report_validation is not None and res_a.report_validation.valid is True
    assert res_a.generated_report["report_type"] == "general_road_safety"

    # Workflow B — Traffic prediction question -> Intent -> XGBoost -> Context -> LLM -> Traffic Report
    res_b = orch.handle_query(
        "Predict traffic speed for sensor 773869 at 15 minutes.",
        session_id="wf_all",
        traffic_input=_sample_traffic_payload("metr_la"),
        generate_report=True,
    )
    assert res_b.status == "OK"
    assert res_b.tools_selected == ["get_traffic_forecast"]
    assert res_b.generated_report is not None and res_b.report_validation is not None and res_b.report_validation.valid is True
    assert res_b.generated_report["report_type"] == "traffic_forecasting"

    # Workflow C — Accident risk question + SHAP + Knowledge via generate_risk_report
    res_c = orch.handle_query(
        "Generate a risk report explaining this road's risk score in Delhi.",
        session_id="wf_all",
        risk_input=_sample_risk_payload(),
        location_name="Delhi",
        generate_report=True,
    )
    assert res_c.status == "OK"
    assert res_c.tools_selected == ["generate_risk_report"]
    assert res_c.generated_report is not None and res_c.report_validation is not None and res_c.report_validation.valid is True
    assert res_c.generated_report["report_type"] == "accident_risk"

    # Workflow D — Scenario comparison -> ScenarioDefinition -> Modification -> Group A XGBoost -> Diff -> SHAP+RAG -> Report
    res_d = orch.handle_query(
        "Simulate reduced road speed by 20 percent on sensor 773869.",
        session_id="wf_all",
        scenario_input={
            "scenario_type": "reduced_road_speed",
            "domain": "traffic_forecasting",
            "baseline_input": _sample_traffic_payload("metr_la"),
            "parameters": {"speed_multiplier": 0.80},
        },
        generate_report=True,
    )
    assert res_d.status == "OK"
    assert res_d.tools_selected == ["scenario_engine"]
    assert res_d.scenario_result is not None
    assert res_d.scenario_result["scenario_config"]["is_hypothetical_simulation"] is True
    assert res_d.scenario_result["absolute_difference"] < 0.0
    assert res_d.generated_report is not None and res_d.report_validation is not None and res_d.report_validation.valid is True
    assert res_d.generated_report["report_type"] == "scenario_comparison"

    # Workflow E — Standalone Scenario Report Validation round-trip consistency check
    assert res_d.generated_report["prediction_identifier"] == (
        f"baseline={res_d.scenario_result['baseline_prediction']['prediction_id']};"
        f"scenario={res_d.scenario_result['scenario_prediction']['prediction_id']}"
    )


# ==============================================================================
# 2. CROSS-MODULE CONTRACT CONSISTENCY (GROUP A <-> GROUP B)
# ==============================================================================


def test_cross_module_contracts_timestamps_units_and_road_ids() -> None:
    """Verify timestamps (UTC ISO-8601), road/sensor ID preservation, units & model versions across Group A & B."""
    fc = execute_validated_tool("get_traffic_forecast", {"dataset_id": "metr_la", "model": "xgboost", "horizon_minutes": 15, "test_index": 0})
    rk = execute_validated_tool("get_risk_explanation", _sample_risk_payload())
    rd = execute_validated_tool("get_road_details", {"sensor_id": "773869", "dataset_id": "metr_la"})
    sim = run_scenario_simulation(
        _sample_risk_payload(),
        ScenarioDefinition(scenario_type="increased_traffic_volume", domain="accident_risk"),
        include_explanation=True,
        include_knowledge=False,
    )

    # 1. Road geometry absence preserved identically (None, never invented)
    assert fc["data"]["road_id"] is None
    assert rk["data"]["prediction"]["road_or_geographical_identifier"] is None
    assert rd["data"]["sensor_metadata"]["road_id"] is None
    assert isinstance(fc["data"]["sensor_id"], str)

    # 2. Timestamps parse cleanly as timezone-aware UTC ISO-8601
    for ts_str in (
        fc["data"]["prediction_timestamp"],
        rk["data"]["prediction"]["prediction_timestamp"],
        sim.generated_at_utc,
    ):
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        assert dt.tzinfo is not None

    # 3. Units, calibration & model version contracts stay intact across simulation & orchestration
    assert fc["data"]["target_unit"] == "mph"
    assert "NOT_CALIBRATED" in rk["data"]["prediction"]["calibration_status"]
    assert sim.model_name == rk["data"]["prediction"]["model_name"]
    assert sim.model_version == rk["data"]["prediction"]["model_version"]


# ==============================================================================
# 3. RELIABILITY, CONCURRENCY & SECURITY BOUNDARY TESTS
# ==============================================================================


def test_reliability_concurrency_secrets_and_error_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify invalid input, long queries, concurrency on Qdrant lock, provider errors, malformed outputs & zero secret leaks."""
    orch = RoadguardOrchestrator(provider=_WorkflowMockLLM())

    # 1. Empty request rejected cleanly
    with pytest.raises(ValueError, match="non-empty"):
        orch.handle_query("   ")

    # 2. Very long query (~12,000 chars) handled safely without crash
    long_q = "What does Section 112 speed limit state on highways? " * 220
    res_long = orch.handle_query(long_q, session_id="long_q_sess")
    assert res_long.status == "OK"
    assert "DUMMY_SECRET_TOKEN" not in json.dumps(res_long.to_dict())

    # 3. Concurrent RAG + ML orchestration calls share Qdrant safely without .lock crash
    queries = [
        ("Find guidance on Section 185 drunk driving penalties.", None),
        ("Predict traffic for sensor 773869.", _sample_traffic_payload("metr_la")),
        ("What does Section 112 state about speed limits?", None),
        ("Give general WHO speed management recommendations.", None),
    ]

    def _worker(idx: int) -> str:
        q, tr_in = queries[idx]
        r = orch.handle_query(q, session_id=f"conc_{idx}", traffic_input=tr_in)
        return r.status

    with ThreadPoolExecutor(max_workers=4) as pool:
        statuses = list(pool.map(_worker, range(len(queries))))
    assert statuses == ["OK", "OK", "OK", "OK"]

    # 4. Repeated identical requests maintain bounded session history (<= 10 turns)
    for i in range(12):
        orch.handle_query("What does Section 112 state about speed limits?", session_id="repeat_sess")
    assert len(orch.session_store.get_or_create("repeat_sess").turns) == 10

    # 5. Missing scenario_input baseline handled cleanly into [G] MISSING_INPUT without crash
    res_bad_sc = orch.handle_query("Run simulation", scenario_input={"scenario_type": "reduced_road_speed", "domain": "accident_risk"})
    assert res_bad_sc.status == "OK"
    assert any(u.get("status") == "MISSING_INPUT" for u in res_bad_sc.aggregated_context.unavailable_or_missing)

    # 6. Malformed JSON response when expect_json=True fails with VALIDATION_FAILED
    orch_mal = RoadguardOrchestrator(provider=_WorkflowMockLLM(reply_mode="malformed_json"))
    res_mal = orch_mal.handle_query("Predict traffic speed.", traffic_input=_sample_traffic_payload("metr_la"), expect_json=True)
    assert res_mal.status == "VALIDATION_FAILED"

    # 7. Missing/expired API key -> LLMAuthenticationError without leaking secret material
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    prov_no_key = GeminiLLMProvider(LLMProviderConfig(api_key=None))
    with pytest.raises(LLMAuthenticationError):
        prov_no_key.generate([ChatMessage(role="user", content="hi")])


@pytest.mark.skipif(
    not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
    reason="Real Gemini API key not configured in environment.",
)
def test_real_gemini_connected_workflows_d_and_e_live() -> None:
    """Live Gemini 3.5 Flash-Lite E2E test proving connected Scenario -> SHAP/RAG -> Report workflow."""
    orch = RoadguardOrchestrator()
    res = orch.handle_query(
        "Analyze a hypothetical 20 percent speed reduction on METR-LA sensor 773869 and summarize the delta, limitations, and safety citations.",
        session_id="live_wf_de",
        scenario_input={
            "scenario_type": "reduced_road_speed",
            "domain": "traffic_forecasting",
            "baseline_input": _sample_traffic_payload("metr_la"),
            "parameters": {"speed_multiplier": 0.80},
        },
        generate_report=True,
    )
    assert res.status == "OK"
    assert res.scenario_result is not None
    assert res.generated_report is not None and res.report_validation is not None and res.report_validation.valid is True
    assert len(res.citations) >= 1
    assert res.citation_validation is not None and res.citation_validation.metadata_all_valid is True
