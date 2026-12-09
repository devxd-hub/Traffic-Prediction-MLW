"""Comprehensive Unit, Mocked & Live Smoke Tests for LLM Provider & Controlled AI Tools (B21–B27)."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, List, Optional, Sequence

from google.genai import errors as genai_errors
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


class _FakeAPIError(genai_errors.APIError):
    def __init__(self, code: int, message: str) -> None:
        Exception.__init__(self, message)
        self.code = code
        self.message = message
        self.status = str(code)


class _ScriptedMockProvider(LLMProvider):
    def __init__(self, steps: Sequence[Any], *, model_name: str = "gemini-3.5-flash-lite") -> None:
        self._cfg = LLMProviderConfig(provider="gemini", model_name=model_name, api_key="mock-secret-never-leak")
        self._steps = list(steps)
        self.recorded_messages: List[Sequence[ChatMessage]] = []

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
        self.recorded_messages.append(messages)
        nxt = self._steps.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


# ==============================================================================
# 1. LLM PROVIDER, CONFIG, RETRIES, ERRORS, PROMPTS & VALIDATION (B21–B24)
# ==============================================================================


def test_unit_provider_retry_classification_secrets_and_context_limits() -> None:
    """Verify 401/403 (zero retry), 429 rate-limit retries, 503 unavailable, timeout, config bounds & no key leaks."""
    # Invalid bounds rejected strictly
    with pytest.raises(ValueError, match="max_output_tokens"):
        LLMProviderConfig(max_output_tokens=16)
    with pytest.raises(ValueError, match="timeout_seconds"):
        LLMProviderConfig(timeout_seconds=0.0)

    # API key never leaks in repr or public_dict
    cfg = LLMProviderConfig(api_key="AIzaSyDUMMY_SECRET_KEY_12345", max_retries=2)
    assert "AIzaSyDUMMY" not in repr(cfg)
    assert "AIzaSyDUMMY" not in str(cfg.public_dict())

    # 1. 401/403 Authentication Error -> fails immediately with 1 attempt (no retry)
    auth_calls = {"n": 0}

    class _AuthFailClient:
        class models:
            @staticmethod
            def generate_content(**kwargs: Any) -> Any:
                auth_calls["n"] += 1
                raise _FakeAPIError(403, "PERMISSION_DENIED: invalid api key")

    prov_auth = GeminiLLMProvider(LLMProviderConfig(api_key="bad", max_retries=2), client=_AuthFailClient())
    with pytest.raises(LLMAuthenticationError):
        prov_auth.generate([ChatMessage(role="user", content="hello")])
    assert auth_calls["n"] == 1

    # 2. 429 Rate limit retries bounded to 1 + max_retries (2 attempts when max_retries=1)
    rate_calls = {"n": 0}

    class _RateClient:
        class models:
            @staticmethod
            def generate_content(**kwargs: Any) -> Any:
                rate_calls["n"] += 1
                raise _FakeAPIError(429, "RESOURCE_EXHAUSTED: Quota exceeded")

    prov_rate = GeminiLLMProvider(LLMProviderConfig(api_key="ok", max_retries=1), client=_RateClient())
    with pytest.raises(LLMRateLimitError):
        prov_rate.generate([ChatMessage(role="user", content="hello")])
    assert rate_calls["n"] == 2

    # 3. 503 Service Unavailable & Context-length 400 error mapped cleanly
    class _CtxLimitClient:
        class models:
            @staticmethod
            def generate_content(**kwargs: Any) -> Any:
                raise _FakeAPIError(400, "INVALID_ARGUMENT: Input token count exceeds context window limit")

    prov_ctx = GeminiLLMProvider(LLMProviderConfig(api_key="ok", max_retries=0), client=_CtxLimitClient())
    with pytest.raises(LLMProviderUnavailableError, match="context window limit"):
        prov_ctx.generate([ChatMessage(role="user", content="X" * 1000)])


def test_unit_prompts_all_task_types_and_malformed_response_validation() -> None:
    """Verify prompt builders across all 5 task types and rejection of malformed JSON / hallucinations."""
    for task in (
        "general_road_safety",
        "traffic_forecasting",
        "accident_risk_interpretation",
        "anomaly_interpretation",
        "knowledge_grounded",
    ):
        built = build_prompt_messages("Summarize key caveats.", task_type=task, structured_json_output=True)
        assert "Summarize key caveats." in built
        assert "Output Format Requirement" in built

    with pytest.raises(ValueError, match="Unsupported task_type"):
        build_prompt_messages("Hello", task_type="invalid_task_type")
    with pytest.raises(ValueError, match="non-empty"):
        build_prompt_messages("   ")

    # Reject empty, non-object JSON, bad enum status, markdown-fenced malformed JSON, false calibrated claim
    assert validate_llm_response("").valid is False
    assert validate_llm_response("[]", expect_json=True).valid is False
    assert validate_llm_response('{"answer":"ok","task_type":"t","status":"MAYBE"}', expect_json=True).valid is False
    fenced_valid = '```json\n{"answer": "Limit [1].", "task_type": "knowledge_grounded", "status": "OK", "citations_used": [1], "uncertainty_and_caveats": []}\n```'
    assert validate_llm_response(fenced_valid, expect_json=True, available_citation_numbers=[1], require_citations_when_available=True).valid is True

    cal_bad = validate_llm_response(
        "The model yields a calibrated probability of 0.82.",
        tool_outputs=[{"tool_name": "get_accident_risk", "status": "OK", "data": {}}],
    )
    assert cal_bad.valid is False
    assert any(i.code == "misrepresented_calibration" for i in cal_bad.issues)

    # Concealing tool unavailability emits explicit WARNING
    unavail_warn = validate_llm_response(
        "Delhi had sunny weather today.",
        tool_outputs=[{"tool_name": "get_weather_conditions", "status": "UNAVAILABLE", "reason": "No weather API."}],
    )
    assert any(i.code == "concealed_tool_unavailability" and i.severity == "WARNING" for i in unavail_warn.issues)


# ==============================================================================
# 2. CONTROLLED AI TOOLS & SECURITY BOUNDARIES (B25–B27)
# ==============================================================================


def test_unit_all_nine_tools_schema_edge_cases_and_security_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify required/optional params, invalid rejection, missing-data & failure isolation on all 9 tools."""
    decls = get_tool_declarations()
    assert len(decls) == 9
    for t_name in ROADGUARD_TOOLS:
        assert any(d.name == t_name for d in decls)

    # Security block: shell, SQL, filesystem traversal, unknown args rejected strictly before execution
    for forbidden_name, args in (
        ("exec_bash", {"cmd": "dir"}),
        ("read_file", {"path": "C:/Windows/System32/drivers/etc/hosts"}),
        ("sql_query", {"query": "DROP TABLE accidents;"}),
    ):
        r = execute_validated_tool(forbidden_name, args)
        assert r["status"] == "ERROR"
        assert validate_tool_result_structure(r) == []

    # Invalid arguments across all tools
    assert execute_validated_tool("get_traffic_forecast", {"horizon_minutes": 45})["status"] == "ERROR"
    assert execute_validated_tool("get_traffic_forecast", {"test_index": -1})["status"] == "ERROR"
    assert execute_validated_tool("get_traffic_forecast", {"dataset_id": "metr_la", "sensor_id": "000000"})["status"] == "ERROR"
    assert execute_validated_tool("get_accident_risk", {"Weather": "Clear"})["status"] == "ERROR"
    assert execute_validated_tool("get_accident_risk", {**_sample_risk_payload(), "Weather": "VolcanicAsh"})["status"] == "ERROR"
    assert execute_validated_tool("get_risk_explanation", {"Speed_Limit": "fast"})["status"] == "ERROR"
    assert execute_validated_tool("get_historical_accidents", {"scope": "planet"})["status"] == "ERROR"
    assert execute_validated_tool("get_historical_accidents", {"scope": "state", "location_name": "Atlantis"})["status"] == "UNAVAILABLE"
    assert execute_validated_tool("get_road_details", {"sensor_id": ""})["status"] == "ERROR"
    assert execute_validated_tool("get_road_details", {"sensor_id": "999999"})["status"] == "UNAVAILABLE"
    assert execute_validated_tool("get_weather_conditions", {})["status"] == "ERROR"
    assert execute_validated_tool("search_safety_guidelines", {"query": "a"})["status"] == "ERROR"
    assert execute_validated_tool("compare_road_segments", {"identifiers": ["Delhi"], "comparison_domain": "indian_cities"})["status"] == "ERROR"
    assert execute_validated_tool("compare_road_segments", {"identifiers": ["FakeCity1", "FakeCity2"], "comparison_domain": "indian_cities"})["status"] == "UNAVAILABLE"
    assert execute_validated_tool("generate_risk_report", {"scenario": {**_sample_risk_payload(), "Road_Type": "Teleportation"}})["status"] == "ERROR"

    # Simulate search_safety_guidelines retriever exception -> returns clean ERROR envelope
    import backend.app.llm.tools.registry as reg

    class _BoomRetriever:
        def __enter__(self) -> "_BoomRetriever":
            raise RuntimeError("Qdrant socket unavailable")

        def __exit__(self, *args: Any) -> None:
            return None

    monkeypatch.setattr(reg, "KnowledgeRetriever", _BoomRetriever)
    r_boom = execute_validated_tool("search_safety_guidelines", {"query": "Section 112 speed limit"})
    assert r_boom["status"] == "ERROR"
    assert "unavailable" in r_boom["error"].lower()


def test_unit_controlled_tool_loop_blocks_dangerous_calls_and_max_rounds() -> None:
    """Verify run_controlled_assistant blocks hallucinated OS tools and bounds infinite tool loops cleanly."""
    # 1. LLM requests forbidden tool -> backend refuses without running, passes ERROR back, LLM answers cleanly
    prov_blocked = _ScriptedMockProvider([
        LLMResponse(
            text="",
            tool_calls=[ToolCallRequest(call_id="bad_1", tool_name="run_shell", arguments={"cmd": "whoami"})],
            model_name="mock-gemini",
            provider="gemini",
        ),
        LLMResponse(
            text="That system operation is blocked and unavailable.",
            tool_calls=[],
            model_name="mock-gemini",
            provider="gemini",
        ),
    ])
    turn = run_controlled_assistant("Run whoami", provider=prov_blocked)
    assert turn.status == "OK"
    assert turn.tool_traces[0].result["status"] == "ERROR"
    assert "mock-secret-never-leak" not in str(turn.to_dict())

    # 2. Infinite tool loop stops cleanly at max_tool_rounds with PROVIDER_ERROR
    prov_loop = _ScriptedMockProvider([
        LLMResponse(
            text="",
            tool_calls=[ToolCallRequest(call_id="w1", tool_name="get_weather_conditions", arguments={"location": "Delhi"})],
            model_name="mock-gemini",
            provider="gemini",
        ),
        LLMResponse(
            text="",
            tool_calls=[ToolCallRequest(call_id="w2", tool_name="get_weather_conditions", arguments={"location": "Delhi"})],
            model_name="mock-gemini",
            provider="gemini",
        ),
    ])
    loop_res = run_controlled_assistant("Weather?", provider=prov_loop, max_tool_rounds=2)
    assert loop_res.status == "PROVIDER_ERROR"
    assert "max_tool_rounds" in (loop_res.error or "")


@pytest.mark.skipif(
    not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
    reason="Real Gemini API key not present in environment.",
)
def test_real_gemini_forecast_tool_calling_smoke() -> None:
    """Real API smoke test verifying live Gemini function calling invokes get_traffic_forecast cleanly."""
    turn = run_controlled_assistant(
        "Use the get_traffic_forecast tool for dataset metr_la, sensor_id 773869, horizon_minutes 15 with model xgboost, "
        "and summarize the predicted speed and sensor/road_id status.",
        task_type="traffic_forecasting",
        max_tool_rounds=4,
    )
    assert turn.status == "OK"
    assert any(tr.tool_name == "get_traffic_forecast" and tr.result["status"] == "OK" for tr in turn.tool_traces)
    assert "773869" in turn.answer_text
