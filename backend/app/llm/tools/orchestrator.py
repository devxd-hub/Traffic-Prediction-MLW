"""Controlled LLM + Tool Calling Orchestrator (B26–B27)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from backend.app.llm.provider import (
    ChatMessage,
    GeminiLLMProvider,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    ROADGUARD_SYSTEM_PROMPT,
    ResponseValidationResult,
    build_prompt_messages,
    validate_llm_response,
    validate_tool_result_structure,
)
from .registry import execute_validated_tool, get_tool_declarations


@dataclass(frozen=True)
class ToolExecutionTrace:
    round_index: int
    tool_name: str
    arguments: Dict[str, Any]
    result: Dict[str, Any]


@dataclass(frozen=True)
class AssistantTurnResult:
    """Complete auditable result of a controlled user -> LLM -> tool -> validation turn."""

    status: str  # OK | PROVIDER_ERROR | VALIDATION_FAILED
    answer_text: str
    model_name: str
    provider: str
    tool_traces: List[ToolExecutionTrace] = field(default_factory=list)
    citations: List[Dict[str, Any]] = field(default_factory=list)
    response_validation: Optional[ResponseValidationResult] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "answer_text": self.answer_text,
            "model_name": self.model_name,
            "provider": self.provider,
            "tool_traces": [asdict(t) for t in self.tool_traces],
            "citations": list(self.citations),
            "response_validation": self.response_validation.to_dict() if self.response_validation else None,
            "error": self.error,
        }


def run_controlled_assistant(
    user_query: str,
    *,
    provider: Optional[LLMProvider] = None,
    task_type: str = "general_road_safety",
    max_tool_rounds: int = 4,
    expect_json: bool = False,
) -> AssistantTurnResult:
    """Execute controlled workflow: User -> LLM tool call -> backend validation -> execution -> LLM synthesis."""
    llm = provider or GeminiLLMProvider()
    declarations = get_tool_declarations()

    prompt_text = build_prompt_messages(
        user_query,
        task_type=task_type,
        structured_json_output=expect_json,
    )
    history: List[ChatMessage] = [ChatMessage(role="user", content=prompt_text)]
    traces: List[ToolExecutionTrace] = []
    collected_citations: List[Dict[str, Any]] = []
    raw_tool_outputs: List[Dict[str, Any]] = []

    last_resp: Optional[LLMResponse] = None
    for round_idx in range(1, max_tool_rounds + 1):
        try:
            resp = llm.generate(
                history,
                system_instruction=ROADGUARD_SYSTEM_PROMPT,
                tools=declarations,
                response_mime_type="application/json" if expect_json else None,
            )
            last_resp = resp
        except LLMProviderError as exc:
            return AssistantTurnResult(
                status="PROVIDER_ERROR",
                answer_text="",
                model_name=llm.config.model_name,
                provider=llm.config.provider,
                tool_traces=traces,
                citations=collected_citations,
                error=str(exc),
            )

        if not resp.tool_calls:
            avail_nums = [int(c["citation_number"]) for c in collected_citations] if collected_citations else None
            val_res = validate_llm_response(
                resp.text,
                expect_json=expect_json,
                available_citation_numbers=avail_nums,
                require_citations_when_available=bool(collected_citations),
                tool_outputs=raw_tool_outputs,
            )
            return AssistantTurnResult(
                status="OK" if val_res.valid else "VALIDATION_FAILED",
                answer_text=resp.text,
                model_name=resp.model_name,
                provider=resp.provider,
                tool_traces=traces,
                citations=collected_citations,
                response_validation=val_res,
                error=None if val_res.valid else "; ".join(i.message for i in val_res.issues if i.severity == "ERROR"),
            )

        # Record assistant tool call turn and validate/execute every requested tool strictly on backend
        history.append(
            ChatMessage(
                role="assistant",
                content=resp.text,
                tool_calls=resp.tool_calls,
                raw_model_content=resp.raw_model_content,
            )
        )
        for tc in resp.tool_calls:
            tool_out = execute_validated_tool(tc.tool_name, tc.arguments)
            struct_issues = validate_tool_result_structure(tool_out)
            if any(i.severity == "ERROR" for i in struct_issues):
                tool_out = {
                    "tool_name": tc.tool_name,
                    "status": "ERROR",
                    "error": "Tool produced malformed output rejected by backend validator.",
                }
            traces.append(ToolExecutionTrace(round_index=round_idx, tool_name=tc.tool_name, arguments=tc.arguments, result=tool_out))
            raw_tool_outputs.append(tool_out)

            # Capture verified citations emitted by retrieval / report tools cleanly
            if tool_out.get("status") == "OK":
                data = tool_out.get("data") or {}
                for c in data.get("citations") or []:
                    if c not in collected_citations:
                        collected_citations.append(c)
                g_ctx = (data.get("safety_guidelines_context") or {}).get("data") or {}
                for c in g_ctx.get("citations") or []:
                    if c not in collected_citations:
                        collected_citations.append(c)

            history.append(
                ChatMessage(
                    role="tool",
                    tool_name=tc.tool_name,
                    tool_response=tool_out,
                )
            )

    return AssistantTurnResult(
        status="PROVIDER_ERROR",
        answer_text=last_resp.text if last_resp else "",
        model_name=llm.config.model_name,
        provider=llm.config.provider,
        tool_traces=traces,
        citations=collected_citations,
        error=f"Exceeded max_tool_rounds={max_tool_rounds} without final answer.",
    )
