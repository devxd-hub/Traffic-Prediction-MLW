"""Tests for ROADGUARD Group B B28-B32 Query Intent, Context Aggregation, Orchestration & Session Memory."""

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
    SUPPORTED_INTENTS,
    SessionContextStore,
)
from backend.app.llm.provider import (  # noqa: E402
    ChatMessage,
    LLMProvider,
    LLMProviderConfig,
    LLMProviderUnavailableError,
    LLMResponse,
    ToolDeclaration,
)
from training.ml_runner import _sample_anomaly_payload, _sample_risk_payload, _sample_traffic_payload  # noqa: E402


class _CapturingMockLLM(LLMProvider):
    """Deterministic mock LLM capturing prompt text & returning context-grounded answers."""

    def __init__(self, reply_fn: Optional[Any] = None, error: Optional[Exception] = None) -> None:
        self._cfg = LLMProviderConfig(provider="gemini", model_name="mock-gemini-2.5-flash", api_key="mock")
        self.reply_fn = reply_fn
        self.error = error
        self.captured_prompts: List[str] = []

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
        self.captured_prompts.append(messages[-1].content)
        if self.error is not None:
            raise self.error
        txt = self.reply_fn(messages[-1].content) if self.reply_fn else "Grounded response citing [1]."
        return LLMResponse(text=txt, tool_calls=[], model_name="mock-gemini-2.5-flash", provider="gemini")


def test_intent_classifier_all_categories_and_llm_disambiguation() -> None:
    assert set(SUPPORTED_INTENTS) == {
        "traffic_prediction",
        "road_risk_explanation",
        "historical_analysis",
        "safety_guidance",
        "scenario_comparison",
        "general_road_safety",
    }
    clf = IntentClassifier()
    assert clf.classify("Predict traffic for this observation.").intent == "traffic_prediction"
    assert clf.classify("Explain this road's risk score.").intent == "road_risk_explanation"
    r_anom = clf.classify("Why was this traffic observation flagged?")
    assert r_anom.intent == "road_risk_explanation" and r_anom.sub_focus == "anomaly_explanation"
    assert clf.classify("Find road-safety guidance about speeding.").intent == "safety_guidance"
    assert clf.classify("Compare these two road segments.").intent == "scenario_comparison"
    assert clf.classify("Show historical accident statistics in Delhi.").intent == "historical_analysis"
    assert clf.classify("Give me general information about road safety.").intent == "general_road_safety"

    r_prev = clf.classify("What did the previous prediction show?", previous_intent="traffic_prediction")
    assert r_prev.is_follow_up is True and r_prev.sub_focus == "previous_result"

    # Ambiguous query triggers optional LLM disambiguation cleanly
    ambig_mock = _CapturingMockLLM(reply_fn=lambda _: '{"intent": "historical_analysis"}')
    clf_llm = IntentClassifier(llm_provider=ambig_mock)
    r_amb = clf_llm.classify("Tell me more about corridor 7.")
    assert r_amb.intent == "historical_analysis" and r_amb.method == "llm_disambiguated"


def test_orchestration_representative_queries_with_real_ml_rag_and_context_separation() -> None:
    store = SessionContextStore()
    mock_llm = _CapturingMockLLM(
        reply_fn=lambda p: (
            "Forecast speed is summarized [1] (note: uncalibrated / no road geometry)."
            if "[D] RETRIEVED AUTHORITATIVE" in p
            else "Based on real ML outputs and caveats: statistical estimate only, not a confirmed incident."
        )
    )
    orch = RoadguardOrchestrator(provider=mock_llm, session_store=store)

    # 1. "Predict traffic for this observation." (Real XGBoost on valid 12-step sequence)
    res_tr = orch.handle_query(
        "Predict traffic for this observation.",
        session_id="sess_a",
        traffic_input=_sample_traffic_payload("metr_la"),
    )
    assert res_tr.status == "OK"
    assert res_tr.tools_selected == ["get_traffic_forecast"]
    assert res_tr.tool_outputs[0]["status"] == "OK"
    assert res_tr.aggregated_context.ml_predictions[0]["predicted_value_mph"] > 0
    prompt_a = res_tr.aggregated_context.to_structured_prompt_text()
    assert "### [B] ML MODEL PREDICTIONS" in prompt_a

    # 2. Follow-up: "What did the previous prediction show?" in sess_a vs isolated sess_b
    res_fu_a = orch.handle_query("What did the previous prediction show?", session_id="sess_a")
    assert res_fu_a.status == "OK"
    assert res_fu_a.tools_selected == []  # Did not re-run unnecessary tools
    assert res_fu_a.aggregated_context.conversation_context is not None
    assert res_fu_a.aggregated_context.conversation_context["last_traffic_prediction"] is not None

    res_fu_b = orch.handle_query("What did the previous prediction show?", session_id="sess_b")
    assert res_fu_b.aggregated_context.conversation_context is None
    assert any(x["status"] == "MISSING_INPUT" for x in res_fu_b.aggregated_context.unavailable_or_missing)

    # 3. "Explain this road's risk score." (Real LogReg + TreeSHAP / LinearSHAP)
    res_rk = orch.handle_query(
        "Explain this road's risk score.",
        session_id="sess_a",
        risk_input=_sample_risk_payload(),
    )
    assert res_rk.status == "OK"
    assert res_rk.tools_selected == ["get_risk_explanation"]
    assert len(res_rk.aggregated_context.model_explanations) == 1
    p_rk = res_rk.aggregated_context.to_structured_prompt_text()
    assert "### [B] ML MODEL PREDICTIONS" in p_rk and "### [C] MODEL EXPLANATIONS" in p_rk and "HYPOTHETICAL SCENARIO INPUT" in p_rk

    # 4. "Why was this traffic observation flagged?" (Real IsolationForest + TreeSHAP on abrupt drop)
    res_anom = orch.handle_query(
        "Why was this traffic observation flagged?",
        session_id="sess_a",
        anomaly_input=_sample_anomaly_payload("metr_la"),
    )
    assert res_anom.status == "OK"
    assert res_anom.tools_selected == ["anomaly_detection_and_shap"]
    assert res_anom.anomaly_output["event"]["detection_status"] == "STATISTICAL_ANOMALY"
    assert res_anom.anomaly_output["explanation"] is not None

    # 5. "Find road-safety guidance about speeding." (Real Hybrid RAG + Citations)
    res_guide = orch.handle_query("Find road-safety guidance about speeding.", session_id="sess_guide")
    assert res_guide.status == "OK"
    assert res_guide.tools_selected == ["search_safety_guidelines"]
    assert len(res_guide.citations) >= 1
    assert res_guide.citation_validation is not None and res_guide.citation_validation.metadata_all_valid is True

    # 6. "Compare these two road segments." (Real MoRTH cities comparison vs unmapped gap)
    res_cmp = orch.handle_query(
        "Compare these two road segments: Delhi and Bengaluru.",
        session_id="sess_cmp",
    )
    assert res_cmp.status == "OK"
    assert res_cmp.tools_selected == ["compare_road_segments"]
    assert len(res_cmp.aggregated_context.measured_observations[0]["compared"]) == 2

    # 7. "Give me general information about road safety."
    res_gen = orch.handle_query("Give me general information about road safety.", session_id="sess_gen")
    assert res_gen.status == "OK"
    assert res_gen.intent_result.intent == "general_road_safety"


def test_missing_data_validation_failure_and_provider_error_handling() -> None:
    # Missing scenario inputs for risk query surfaces explicit MISSING_INPUT honestly
    ok_llm = _CapturingMockLLM(reply_fn=lambda _: "Cannot compute scenario score without 12 required scenario inputs.")
    orch = RoadguardOrchestrator(provider=ok_llm)
    res_miss = orch.handle_query("Explain this road's risk score.")
    assert res_miss.status == "OK"
    assert any(x["status"] == "MISSING_INPUT" for x in res_miss.aggregated_context.unavailable_or_missing)

    # Response failing citation validation when RAG chunks were supplied is rejected cleanly
    bad_cit_llm = _CapturingMockLLM(reply_fn=lambda _: "Speeding is illegal without citing sources.")
    orch_bad = RoadguardOrchestrator(provider=bad_cit_llm)
    res_bad = orch_bad.handle_query("Find road-safety guidance about speeding.")
    assert res_bad.status == "VALIDATION_FAILED"
    assert "zero sources" in (res_bad.error or "").lower()

    # Provider outage returns clean PROVIDER_ERROR without crashing or inventing output
    err_llm = _CapturingMockLLM(error=LLMProviderUnavailableError("Provider connection refused"))
    orch_err = RoadguardOrchestrator(provider=err_llm)
    res_err = orch_err.handle_query("Find road-safety guidance about speeding.")
    assert res_err.status == "PROVIDER_ERROR"
    assert res_err.answer_text == ""
    assert "refused" in (res_err.error or "").lower()


@pytest.mark.skipif(
    not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
    reason="Real Gemini API key not configured in environment.",
)
def test_real_gemini_orchestration_e2e() -> None:
    """Real end-to-end orchestration check using live Gemini 2.5 Flash + real Qdrant RAG + real ML."""
    orch = RoadguardOrchestrator()
    res1 = orch.handle_query(
        "Find road-safety guidance about speeding and cite the Motor Vehicles Act or WHO guidelines.",
        session_id="live_e2e_session",
    )
    assert res1.status == "OK"
    assert len(res1.citations) >= 1
    assert res1.citation_validation is not None and res1.citation_validation.metadata_all_valid is True

    # Follow-up traffic prediction + recall in same session
    res2 = orch.handle_query(
        "Predict traffic for this observation on sensor 773869.",
        session_id="live_e2e_session",
        traffic_input=_sample_traffic_payload("metr_la"),
    )
    assert res2.status == "OK"
    assert res2.tools_selected == ["get_traffic_forecast"]

    res3 = orch.handle_query("What did the previous prediction show?", session_id="live_e2e_session")
    assert res3.status == "OK"
    assert res3.intent_result.is_follow_up is True
