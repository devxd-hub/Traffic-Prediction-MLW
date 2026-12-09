"""LLM Response & Tool Output Validation (B24)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

from pydantic import BaseModel, Field, ValidationError

_INLINE_CIT_RE = re.compile(r"\[(\d+)\]")


class StructuredAssistantResponse(BaseModel):
    """Pydantic schema enforced for structured JSON assistant responses."""

    answer: str = Field(..., min_length=1)
    task_type: str = Field(..., min_length=1)
    status: str = Field(..., pattern="^(OK|PARTIAL|UNAVAILABLE)$")
    citations_used: List[int] = Field(default_factory=list)
    uncertainty_and_caveats: List[str] = Field(default_factory=list)


@dataclass(frozen=True)
class ResponseValidationIssue:
    code: str
    severity: str  # ERROR | WARNING
    message: str


@dataclass(frozen=True)
class ResponseValidationResult:
    valid: bool
    parsed_json: Optional[Dict[str, Any]]
    issues: List[ResponseValidationIssue] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "parsed_json": self.parsed_json,
            "issues": [asdict(i) for i in self.issues],
        }


def _strip_json_fences(raw_text: str) -> str:
    txt = raw_text.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
        txt = re.sub(r"\s*```$", "", txt)
    return txt.strip()


def validate_tool_result_structure(result: Mapping[str, Any]) -> List[ResponseValidationIssue]:
    """Reject malformed tool execution payloads before passing them back to an LLM."""
    issues: List[ResponseValidationIssue] = []
    if not isinstance(result, Mapping):
        issues.append(ResponseValidationIssue("malformed_tool_output", "ERROR", "Tool output must be a mapping."))
        return issues
    for req_key in ("tool_name", "status"):
        if req_key not in result or not str(result.get(req_key, "")).strip():
            issues.append(ResponseValidationIssue("malformed_tool_output", "ERROR", f"Tool output missing '{req_key}'."))
    status = str(result.get("status", ""))
    if status not in ("OK", "UNAVAILABLE", "ERROR"):
        issues.append(ResponseValidationIssue("invalid_tool_status", "ERROR", f"Unsupported tool status '{status}'."))
    if status in ("UNAVAILABLE", "ERROR") and not str(result.get("error") or result.get("reason") or "").strip():
        issues.append(ResponseValidationIssue("missing_error_explanation", "ERROR", "Failed/unavailable tool output must provide 'reason' or 'error'."))
    return issues


def validate_llm_response(
    raw_text: str,
    *,
    expect_json: bool = False,
    available_citation_numbers: Optional[Sequence[int]] = None,
    require_citations_when_available: bool = False,
    tool_outputs: Optional[Sequence[Mapping[str, Any]]] = None,
) -> ResponseValidationResult:
    """Validate LLM output against JSON schema, citation traceability & ROADGUARD truthfulness rules."""
    issues: List[ResponseValidationIssue] = []
    if not isinstance(raw_text, str) or not raw_text.strip():
        return ResponseValidationResult(
            valid=False,
            parsed_json=None,
            issues=[ResponseValidationIssue("empty_response", "ERROR", "LLM returned an empty or incomplete response.")],
        )

    parsed_dict: Optional[Dict[str, Any]] = None
    answer_body = raw_text.strip()
    cited_nums: Set[int] = set()

    if expect_json:
        cleaned = _strip_json_fences(raw_text)
        try:
            obj = json.loads(cleaned)
        except Exception as exc:
            return ResponseValidationResult(
                valid=False,
                parsed_json=None,
                issues=[ResponseValidationIssue("invalid_json", "ERROR", f"Invalid JSON response: {exc}")],
            )
        if not isinstance(obj, dict):
            return ResponseValidationResult(
                valid=False,
                parsed_json=None,
                issues=[ResponseValidationIssue("invalid_json_root", "ERROR", "JSON root must be an object.")],
            )
        try:
            model_obj = StructuredAssistantResponse.model_validate(obj)
            parsed_dict = model_obj.model_dump()
            answer_body = model_obj.answer
            cited_nums.update(model_obj.citations_used)
        except ValidationError as exc:
            return ResponseValidationResult(
                valid=False,
                parsed_json=obj,
                issues=[ResponseValidationIssue("schema_validation_failed", "ERROR", f"Missing or invalid required fields: {exc}")],
            )

    for m in _INLINE_CIT_RE.findall(answer_body):
        cited_nums.add(int(m))

    # Citation presence & hallucinated citation number checks
    avail_set = set(available_citation_numbers or [])
    if available_citation_numbers is not None:
        invalid_refs = sorted(n for n in cited_nums if n not in avail_set)
        if invalid_refs:
            issues.append(
                ResponseValidationIssue(
                    "dangling_citations",
                    "ERROR",
                    f"Response references nonexistent citation numbers {invalid_refs} not in available set {sorted(avail_set)}.",
                )
            )
        if require_citations_when_available and avail_set and not cited_nums:
            issues.append(
                ResponseValidationIssue(
                    "missing_citations",
                    "ERROR",
                    "Retrieved citations were supplied, but the response cited zero sources.",
                )
            )

    # Check tool outputs if supplied
    blocked_or_unavail_tools: List[str] = []
    has_uncalibrated_risk_tool = False
    if tool_outputs:
        for t_out in tool_outputs:
            issues.extend(validate_tool_result_structure(t_out))
            t_name = str(t_out.get("tool_name", ""))
            if t_out.get("status") in ("UNAVAILABLE", "ERROR"):
                blocked_or_unavail_tools.append(t_name)
            if t_name in ("get_accident_risk", "get_risk_explanation", "generate_risk_report") and t_out.get("status") == "OK":
                has_uncalibrated_risk_tool = True

    low_ans = answer_body.lower()
    # Guard against unsupported claims contradicting ROADGUARD blockers / calibration status
    if "graph wavenet" in low_ans and any(
        phrase in low_ans for phrase in ("predicted speed from graph wavenet", "graph wavenet forecast is", "graph wavenet predicts")
    ):
        issues.append(
            ResponseValidationIssue(
                "unsupported_model_claim",
                "ERROR",
                "Response claims live Graph WaveNet predictions, which are BLOCKED in A21.",
            )
        )
    if has_uncalibrated_risk_tool and "calibrated probability" in low_ans and "not" not in low_ans and "uncalibrated" not in low_ans:
        issues.append(
            ResponseValidationIssue(
                "misrepresented_calibration",
                "ERROR",
                "Response misstates uncalibrated relative accident-risk scores as calibrated probability.",
            )
        )
    if blocked_or_unavail_tools and ("unavailable" not in low_ans and "blocked" not in low_ans and "not available" not in low_ans and "missing" not in low_ans):
        issues.append(
            ResponseValidationIssue(
                "concealed_tool_unavailability",
                "WARNING",
                f"Tools {blocked_or_unavail_tools} returned UNAVAILABLE/ERROR, but answer did not mention unavailability clearly.",
            )
        )

    has_error = any(i.severity == "ERROR" for i in issues)
    return ResponseValidationResult(valid=not has_error, parsed_json=parsed_dict, issues=issues)
