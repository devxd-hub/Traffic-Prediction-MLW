"""Comprehensive Unit, Mocked & Live End-to-End Orchestration & Grounding Tests (B28–B32)."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, List, Optional, Sequence

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.intelligence.orchestrator import (  # noqa: E402
    IntentClassifier,
    RoadguardOrchestrator,
    SessionContextStore,
)
from backend.app.llm.provider import (  # noqa: E402
    ChatMessage,
    LLMProvider,
    LLMProviderConfig,
    LLMResponse,
    ToolDeclaration,
)
from training.ml_runner import _sample_risk_payload, _sample_traffic_payload  # noqa: E402


class _OrchestrationMockLLM(LLMProvider):
    def __init__(self, reply_fn: Any) -> None:
        self._cfg = LLMProviderConfig(provider="gemini", model_name="gemini-3.5-flash-lite-mock", api_key="mock-key")
        self.reply_fn = reply_fn
        self.prompts: List[str] = []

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
        self.prompts.append(messages[-1].content)
        txt = self.reply_fn(messages[-1].content)
        return LLMResponse(text=txt, tool_calls=[], model_name=self._cfg.model_name, provider="gemini")


# ==============================================================================
# 3. INTENT CLASSIFICATION & ORCHESTRATION WORKFLOWS (B28–B30)
# ==============================================================================


def test_unit_intent_ambiguous_fallback_and_unsupported_requests() -> None:
    """Verify ambiguous fallback behavior and clean routing of unsupported weather / Graph WaveNet queries."""
    # When LLM disambiguator emits invalid JSON, classifier falls back safely without crashing
    bad_llm = _OrchestrationMockLLM(reply_fn=lambda _: "NOT_JSON")
    clf = IntentClassifier(llm_provider=bad_llm)
    res_amb = clf.classify("Help me examine corridor parameters.")
    assert res_amb.intent == "general_road_safety"
    assert res_amb.method == "rule_based"

    # Unsupported requests: Graph WaveNet forecast & live Mumbai weather propagate explicit UNAVAILABLE
    mock_ok = _OrchestrationMockLLM(
        reply_fn=lambda p: "Both Graph WaveNet and weather conditions are blocked or unavailable."
    )
    orch = RoadguardOrchestrator(provider=mock_ok)

    res_gw = orch.handle_query("Predict traffic with Graph WaveNet for sensor 773869.")
    assert res_gw.status == "OK"
    assert res_gw.tools_selected == ["get_traffic_forecast"]
    assert res_gw.tool_outputs[0]["status"] == "UNAVAILABLE"
    assert any(u.get("status") == "UNAVAILABLE" for u in res_gw.aggregated_context.unavailable_or_missing)

    res_wx = orch.handle_query("What are the current weather conditions for Mumbai?")
    assert res_wx.status == "OK"
    assert res_wx.tools_selected == ["get_weather_conditions"]
    assert res_wx.tool_outputs[0]["status"] == "UNAVAILABLE"
    assert "[G] UNAVAILABLE DATA" in res_wx.aggregated_context.to_structured_prompt_text()


def test_unit_cascading_tool_failure_does_not_fabricate_ok_prediction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify tool ERROR puts error into [G] UNAVAILABLE and does not leak fabricated [B] ML predictions."""
    import backend.app.intelligence.orchestrator.pipeline as orch_pipe

    monkeypatch.setattr(
        orch_pipe,
        "execute_validated_tool",
        lambda name, args: {"tool_name": name, "status": "ERROR", "error": "Simulated ML artifact corruption."},
    )
    mock_llm = _OrchestrationMockLLM(reply_fn=lambda p: "Forecast tool error reported as unavailable.")
    orch = RoadguardOrchestrator(provider=mock_llm)
    res = orch.handle_query("Predict traffic for this observation.", traffic_input=_sample_traffic_payload("metr_la"))
    assert res.status == "OK"
    assert res.aggregated_context.ml_predictions == []
    assert any(u.get("status") == "ERROR" for u in res.aggregated_context.unavailable_or_missing)


# ==============================================================================
# 4. GROUNDING, EPISTEMIC SEPARATION & CONVERSATION MEMORY (B31–B32)
# ==============================================================================


def test_unit_grounding_followups_irrelevant_history_conflict_and_false_assumptions() -> None:
    """Verify sensor follow-up memory, topic shift isolation, insufficient evidence & false assumptions."""
    store = SessionContextStore()
    mock_llm = _OrchestrationMockLLM(
        reply_fn=lambda p: (
            "Section 112 speed guidelines apply [1]."
            if "[D] RETRIEVED AUTHORITATIVE KNOWLEDGE FACTS" in p
            else "Based strictly on context: unavailable / not a confirmed incident."
        )
    )
    orch = RoadguardOrchestrator(provider=mock_llm, session_store=store)

    # Turn 1: Traffic prediction records sensor 773869 in session
    res1 = orch.handle_query(
        "Predict traffic for sensor 773869.",
        session_id="conv_mem_1",
        traffic_input=_sample_traffic_payload("metr_la"),
    )
    assert res1.status == "OK"

    # Turn 2: Follow-up referring to "that sensor" resolves 773869 from SessionContextStore without user repeating it
    res2 = orch.handle_query("Show historical road details for that sensor.", session_id="conv_mem_1")
    assert res2.status == "OK"
    assert res2.tools_selected == ["get_road_details"]
    assert res2.tool_outputs[0]["status"] == "OK"
    assert res2.tool_outputs[0]["data"]["sensor_metadata"]["sensor_id"] == "773869"
    assert "### [A] MEASURED OBSERVATIONS" in res2.aggregated_context.to_structured_prompt_text()
    assert "### [G] UNAVAILABLE DATA" in res2.aggregated_context.to_structured_prompt_text()

    # Turn 3: Topic shifts to safety guidelines — irrelevant sensor history does NOT pollute [D] RAG citations
    res3 = orch.handle_query("Find road-safety guidance about speeding under Section 112.", session_id="conv_mem_1")
    assert res3.status == "OK"
    assert res3.tools_selected == ["search_safety_guidelines"]
    assert len(res3.citations) >= 1
    assert "### [D] RETRIEVED AUTHORITATIVE" in res3.aggregated_context.to_structured_prompt_text()
    assert res3.aggregated_context.ml_predictions == []

    # Turn 4: Fresh session lacking history with conflicting/missing inputs surfaces MISSING_INPUT cleanly
    res_new = orch.handle_query("What did that earlier comparison between two segments show?", session_id="brand_new_sess")
    assert any(x.get("status") == "MISSING_INPUT" for x in res_new.aggregated_context.unavailable_or_missing)

    # Turn 5: Unsupported user assumption claiming Graph WaveNet -> response repeating falsehood MUST be rejected
    lying_llm = _OrchestrationMockLLM(
        reply_fn=lambda _: "Predicted speed from Graph WaveNet is 52 mph based on the model."
    )
    orch_lying = RoadguardOrchestrator(provider=lying_llm)
    res_false = orch_lying.handle_query("Since Graph WaveNet predicted 55 mph, what next?", session_id="false_assump")
    assert res_false.status == "VALIDATION_FAILED"
    assert any(i.code == "unsupported_model_claim" for i in res_false.response_validation.issues)


@pytest.mark.skipif(
    not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
    reason="Real Gemini API key not configured in environment.",
)
def test_real_gemini_risk_shap_and_historical_orchestration_e2e() -> None:
    """Live Gemini 3.5 Flash-Lite E2E test verifying risk SHAP + historical + missing weather separation."""
    orch = RoadguardOrchestrator()
    r1 = orch.handle_query(
        "Explain this road's risk score and note calibration status and weather availability.",
        session_id="live_risk_e2e",
        risk_input=_sample_risk_payload(),
    )
    assert r1.status == "OK"
    assert r1.tools_selected == ["get_risk_explanation"]
    assert r1.response_validation is not None and r1.response_validation.valid is True
    assert "### [B] ML MODEL PREDICTIONS" in r1.aggregated_context.to_structured_prompt_text()
    assert "### [C] MODEL EXPLANATIONS" in r1.aggregated_context.to_structured_prompt_text()

    r2 = orch.handle_query(
        "Show historical accident statistics in Delhi.",
        session_id="live_risk_e2e",
    )
    assert r2.status == "OK"
    assert r2.tools_selected == ["get_historical_accidents"]
    assert "Delhi" in r2.answer_text
