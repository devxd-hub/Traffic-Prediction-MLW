"""Tests for ROADGUARD Group B B21-B27 LLM Provider, Prompts, Validation & AI Tools."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, List, Optional, Sequence

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.llm.provider import (  # noqa: E402
    ChatMessage,
    GeminiLLMProvider,
    LLMAuthenticationError,
    LLMProvider,
    LLMProviderConfig,
    LLMProviderUnavailableError,
    LLMRateLimitError,
    LLMResponse,
    LLMTimeoutError,
    PROVIDER_SELECTION_ANALYSIS,
    ROADGUARD_SYSTEM_PROMPT,
    TASK_PROMPT_TEMPLATES,
    ToolCallRequest,
    ToolDeclaration,
    build_prompt_messages,
    validate_llm_response,
    validate_tool_result_structure,
)
from backend.app.llm.tools import (  # noqa: E402
    ROADGUARD_TOOLS,
    execute_validated_tool,
    get_tool_declarations,
    run_controlled_assistant,
)
from training.ml_runner import _sample_risk_payload  # noqa: E402


class _SequenceMockProvider(LLMProvider):
    """Deterministic mock LLM provider returning scripted responses/tool calls."""

    def __init__(self, responses: Sequence[Any]) -> None:
        self._cfg = LLMProviderConfig(provider="gemini", model_name="mock-gemini-2.5-flash", api_key="mock")
        self._queue = list(responses)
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
        item = self._queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_provider_config_and_error_classification(monkeypatch: pytest.MonkeyPatch) -> None:
    assert PROVIDER_SELECTION_ANALYSIS["selected_provider"] == "gemini"
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(EnvironmentError, match="GEMINI_API_KEY"):
        LLMProviderConfig.from_env(require_api_key=True)

    cfg = LLMProviderConfig(provider="gemini", model_name="gemini-2.5-flash", api_key="secret_val", max_retries=0)
    assert "secret_val" not in repr(cfg)
    assert cfg.public_dict()["api_key_configured"] is True

    # Authentication failure when client missing key
    prov_no_key = GeminiLLMProvider(LLMProviderConfig(api_key=None))
    with pytest.raises(LLMAuthenticationError):
        prov_no_key.generate([ChatMessage(role="user", content="Hi")])

    # Fake SDK client throwing timeout and 429 rate limit cleanly classified
    class _ErrClient:
        class models:
            @staticmethod
            def generate_content(**kwargs: Any) -> Any:
                raise TimeoutError("Deadline exceeded waiting for model.")

    prov_to = GeminiLLMProvider(LLMProviderConfig(api_key="x", max_retries=0), client=_ErrClient())
    with pytest.raises(LLMTimeoutError):
        prov_to.generate([ChatMessage(role="user", content="Hi")])


def test_prompt_construction_and_response_validation() -> None:
    assert "NOT_CALIBRATED" in ROADGUARD_SYSTEM_PROMPT
    assert len(TASK_PROMPT_TEMPLATES) == 5
    prompt = build_prompt_messages(
        "What is the legal BAC limit?",
        task_type="knowledge_grounded",
        retrieved_context="[1] MV Act p. 89: 30 mg per 100 ml.",
        citations_block="Sources:\n[1] MV Act 1988",
        structured_json_output=True,
    )
    assert "MV Act p. 89" in prompt and "Output Format Requirement" in prompt

    # Valid structured JSON response
    ok_json = '{"answer": "Limit is 30 mg/100ml [1].", "task_type": "knowledge_grounded", "status": "OK", "citations_used": [1], "uncertainty_and_caveats": []}'
    assert validate_llm_response(ok_json, expect_json=True, available_citation_numbers=[1], require_citations_when_available=True).valid is True

    # Invalid JSON / Missing citations / Dangling citations / Unsupported Graph WaveNet claim
    assert validate_llm_response("{bad_json", expect_json=True).valid is False
    assert validate_llm_response('{"answer": "Missing status"}', expect_json=True).valid is False
    assert validate_llm_response("Empty", expect_json=False, available_citation_numbers=[1], require_citations_when_available=True).valid is False
    assert validate_llm_response("See source [9].", expect_json=False, available_citation_numbers=[1]).valid is False
    assert validate_llm_response("Predicted speed from Graph WaveNet is 60 mph.").valid is False
    assert validate_tool_result_structure({"tool_name": "x", "status": "OK"}) == []
    assert len(validate_tool_result_structure({"tool_name": "x", "status": "ERROR"})) == 1


def test_all_nine_tools_execution_and_validation_and_unavailable_paths() -> None:
    decls = get_tool_declarations()
    assert len(decls) == 9
    assert set(ROADGUARD_TOOLS.keys()) == {
        "get_traffic_forecast",
        "get_accident_risk",
        "get_risk_explanation",
        "get_historical_accidents",
        "get_road_details",
        "get_weather_conditions",
        "search_safety_guidelines",
        "compare_road_segments",
        "generate_risk_report",
    }

    # Unknown tool & extra forbidden parameter rejection
    assert execute_validated_tool("arbitrary_shell", {})["status"] == "ERROR"
    assert execute_validated_tool("get_weather_conditions", {"location": "Delhi", "bad_extra": 1})["status"] == "ERROR"

    # 1. Traffic forecast real XGBoost vs blocked Graph WaveNet
    r_fc = execute_validated_tool("get_traffic_forecast", {"dataset_id": "metr_la", "model": "xgboost", "horizon_minutes": 15, "test_index": 0})
    assert r_fc["status"] == "OK" and r_fc["data"]["predicted_value"] > 0
    r_gw = execute_validated_tool("get_traffic_forecast", {"dataset_id": "metr_la", "model": "graph_wavenet"})
    assert r_gw["status"] == "UNAVAILABLE" and "BLOCKED" in r_gw["reason"]

    # 2 & 3. Accident risk + SHAP risk explanation
    scen = _sample_risk_payload()
    r_rk = execute_validated_tool("get_accident_risk", scen)
    assert r_rk["status"] == "OK" and "NOT_CALIBRATED" in r_rk["data"]["calibration_status"]
    r_ex = execute_validated_tool("get_risk_explanation", scen)
    assert r_ex["status"] == "OK" and len(r_ex["data"]["explanation"]["top_drivers"]) == 5

    # 4. Historical accidents (MoRTH Indian city vs missing unlisted town)
    r_hist = execute_validated_tool("get_historical_accidents", {"location_name": "Delhi", "scope": "city"})
    assert r_hist["status"] == "OK" and len(r_hist["data"]["records"]) >= 1
    assert execute_validated_tool("get_historical_accidents", {"location_name": "NonexistentVillage123", "scope": "city"})["status"] == "UNAVAILABLE"

    # 5. Road details (sensor verified, geometry explicitly unavailable)
    r_rd = execute_validated_tool("get_road_details", {"sensor_id": "773869", "dataset_id": "metr_la"})
    assert r_rd["status"] == "OK" and r_rd["data"]["sensor_metadata"]["road_id"] is None

    # 6. Weather conditions explicitly UNAVAILABLE
    r_wx = execute_validated_tool("get_weather_conditions", {"location": "Bengaluru"})
    assert r_wx["status"] == "UNAVAILABLE"

    # 7. Search safety guidelines (real hybrid RAG + citations)
    r_rag = execute_validated_tool("search_safety_guidelines", {"query": "Section 185 alcohol limit Motor Vehicles Act", "top_k": 3})
    assert r_rag["status"] == "OK" and r_rag["data"]["total_hits"] >= 1

    # 8. Compare sensors & cities
    r_cmp = execute_validated_tool("compare_road_segments", {"identifiers": ["Delhi", "Bengaluru"], "comparison_domain": "indian_cities"})
    assert r_cmp["status"] == "OK" and len(r_cmp["data"]["compared"]) == 2

    # 9. Risk report generation
    r_rep = execute_validated_tool("generate_risk_report", {"scenario": scen, "city_reference": "Delhi", "guideline_query": "speed limits Section 112"})
    assert r_rep["status"] == "OK" and r_rep["data"]["shap_explanation"] is not None


def test_controlled_tool_calling_workflow_mocked_and_failure_handling() -> None:
    # Step 1: Mock LLM requests search_safety_guidelines -> Step 2: Synthesizes cited answer
    mock_prov = _SequenceMockProvider([
        LLMResponse(
            text="",
            tool_calls=[ToolCallRequest(call_id="c1", tool_name="search_safety_guidelines", arguments={"query": "Section 185 drunken driving blood alcohol", "top_k": 2})],
            model_name="mock-gemini",
            provider="gemini",
        ),
        LLMResponse(
            text="Under Section 185 of the Motor Vehicles Act, 1988, driving with blood alcohol exceeding 30 mg per 100 ml is punishable [1].",
            tool_calls=[],
            model_name="mock-gemini",
            provider="gemini",
        ),
    ])
    turn = run_controlled_assistant("What is the drunk driving limit in India?", provider=mock_prov)
    assert turn.status == "OK"
    assert len(turn.tool_traces) == 1
    assert turn.tool_traces[0].result["status"] == "OK"
    assert len(turn.citations) >= 1
    assert turn.response_validation is not None and turn.response_validation.valid is True

    # Provider failure handled gracefully without inventing answers
    fail_prov = _SequenceMockProvider([LLMProviderUnavailableError("503 upstream overloaded")])
    fail_turn = run_controlled_assistant("Forecast speed on sensor 773869", provider=fail_prov)
    assert fail_turn.status == "PROVIDER_ERROR"
    assert fail_turn.answer_text == ""
    assert "503" in (fail_turn.error or "")


@pytest.mark.skipif(
    not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
    reason="Real Gemini API key not present in environment.",
)
def test_real_gemini_live_tool_calling_integration() -> None:
    """Real API integration test (requires outbound HTTPS network access & API key)."""
    turn = run_controlled_assistant(
        "Use the get_historical_accidents tool to report Delhi's 2024 road accidents and fatalities, "
        "and mention any missing weather data if I also ask for current weather via get_weather_conditions.",
        task_type="general_road_safety",
    )
    assert turn.status == "OK"
    assert len(turn.tool_traces) >= 1
    assert "Delhi" in turn.answer_text
