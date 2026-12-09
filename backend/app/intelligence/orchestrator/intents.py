"""Query Intent Classification & Minimal Tool Selection Planner (B28)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from backend.app.llm.provider import ChatMessage, LLMProvider

SUPPORTED_INTENTS: Tuple[str, ...] = (
    "traffic_prediction",
    "road_risk_explanation",
    "historical_analysis",
    "safety_guidance",
    "scenario_comparison",
    "general_road_safety",
)

_FOLLOWUP_RE = re.compile(
    r"\b(previous|earlier|last|prior|that\s+prediction|that\s+score|that\s+road|this\s+observation|those\s+two|it\s+flagged|earlier\s+comparison|before)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class IntentClassificationResult:
    """Result of B28 intent classification including follow-up & sub-focus cues."""

    intent: str
    confidence: float
    method: str  # rule_based | structured_input_hint | llm_disambiguated | session_followup
    is_follow_up: bool
    sub_focus: Optional[str] = None  # e.g. "anomaly_explanation" | "risk_shap" | "forecast" | "previous_result"
    matched_signals: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_INTENT_RULES: Tuple[Tuple[str, Tuple[Tuple[str, float], ...]], ...] = (
    (
        "scenario_comparison",
        (
            (r"\bcompare\b", 3.0),
            (r"\bcomparison\b", 2.5),
            (r"\bversus\b|\bvs\.?\b", 2.5),
            (r"\bbetween\b.*\band\b", 1.5),
        ),
    ),
    (
        "traffic_prediction",
        (
            (r"\bpredict\b.*\b(traffic|speed|flow)\b", 3.0),
            (r"\bforecast\b", 3.0),
            (r"\btraffic\s+prediction\b", 3.0),
            (r"\b(15|30|60)\s*(min|minute|minutes|m)\b", 2.0),
            (r"\bgraph\s*wavenet\b", 2.0),
            (r"\bnext\s+speed\b", 2.5),
        ),
    ),
    (
        "road_risk_explanation",
        (
            (r"\brisk\s+score\b", 3.0),
            (r"\baccident\s+risk\b", 3.0),
            (r"\bexplain\b.*\b(risk|score|flagged|anomaly|prediction)\b", 3.0),
            (r"\bwhy\b.*\b(flagged|anomal|risky|high\s+risk)\b", 3.0),
            (r"\bshap\b", 2.5),
            (r"\banomaly\b|\banomalous\b", 2.5),
            (r"\brisk\s+report\b", 3.0),
        ),
    ),
    (
        "historical_analysis",
        (
            (r"\bhistorical\b", 3.0),
            (r"\baccidents?\s+(in|for|data|statistics|count|trend)\b", 2.5),
            (r"\bfatalities?\b", 2.5),
            (r"\bmorth\b", 2.5),
            (r"\bsensor\s+(details|stats|metadata|history)\b", 2.5),
            (r"\broad\s+details\b", 2.5),
            (r"\bweather\b", 2.0),
        ),
    ),
    (
        "safety_guidance",
        (
            (r"\bsafety\s+(guidance|guideline|guidelines|rule|rules|manual)\b", 3.0),
            (r"\bmotor\s+vehicles?\s+act\b", 3.0),
            (r"\bsection\s+\d+[a-z]?\b", 3.0),
            (r"\b(penalty|fine|law|regulation|helmet|seat\s*belt|blood\s+alcohol|speeding\s+guidance)\b", 2.2),
            (r"\bwho\b|\bnhai\b|\bsave\s+lives\b|\baudit\b", 2.0),
        ),
    ),
    (
        "general_road_safety",
        (
            (r"\bgeneral\b.*\broad\s+safety\b", 3.0),
            (r"\broad\s+safety\b", 1.2),
            (r"\btraffic\s+safety\b", 1.2),
        ),
    ),
)


class IntentClassifier:
    """Lightweight deterministic rule classifier with optional LLM fallback for ambiguous queries."""

    def __init__(self, llm_provider: Optional[LLMProvider] = None) -> None:
        self.llm_provider = llm_provider

    def classify(
        self,
        query: str,
        *,
        has_traffic_input: bool = False,
        has_risk_input: bool = False,
        has_anomaly_input: bool = False,
        previous_intent: Optional[str] = None,
    ) -> IntentClassificationResult:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        q = query.strip()
        q_low = q.lower()
        is_follow_up = bool(_FOLLOWUP_RE.search(q_low))

        # Check explicit anomaly signal cleanly
        is_anomaly_focus = has_anomaly_input or bool(re.search(r"\b(flagged|anomal|outage|isolation\s*forest)\b", q_low))
        is_report_focus = "risk report" in q_low or "generate report" in q_low

        # Pure follow-up recall questions (e.g., "What did the previous prediction show?")
        if is_follow_up and any(w in q_low for w in ("what did", "show earlier", "repeat", "previous prediction", "earlier comparison", "previous report")) and not (has_traffic_input or has_risk_input or has_anomaly_input):
            resolved_intent = previous_intent or "traffic_prediction"
            return IntentClassificationResult(
                intent=resolved_intent,
                confidence=0.92,
                method="session_followup",
                is_follow_up=True,
                sub_focus="previous_result",
                matched_signals=["followup_recall"],
            )

        # Structured payload cues provide strong signal alongside text
        scores: Dict[str, float] = {k: 0.0 for k in SUPPORTED_INTENTS}
        signals: Dict[str, List[str]] = {k: [] for k in SUPPORTED_INTENTS}

        if has_traffic_input:
            scores["traffic_prediction"] += 2.5
            signals["traffic_prediction"].append("structured_traffic_input")
        if has_risk_input:
            scores["road_risk_explanation"] += 2.5
            signals["road_risk_explanation"].append("structured_risk_input")
        if has_anomaly_input:
            scores["road_risk_explanation"] += 2.5
            signals["road_risk_explanation"].append("structured_anomaly_input")

        for intent_name, patterns in _INTENT_RULES:
            for pat, wt in patterns:
                if re.search(pat, q_low):
                    scores[intent_name] += wt
                    signals[intent_name].append(pat)

        ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
        top_intent, top_score = ranked[0]
        second_score = ranked[1][1]

        # Resolve sub_focus concisely
        sub_focus: Optional[str] = None
        if top_intent == "road_risk_explanation":
            if is_anomaly_focus:
                sub_focus = "anomaly_explanation"
            elif is_report_focus:
                sub_focus = "risk_report"
            else:
                sub_focus = "risk_shap"
        elif top_intent == "traffic_prediction":
            sub_focus = "forecast"

        # If confident rule match exists, return immediately without extra LLM call
        if top_score >= 2.0 and (top_score - second_score >= 0.5 or top_score >= 3.0):
            conf = min(0.99, round(0.65 + 0.08 * top_score, 3))
            return IntentClassificationResult(
                intent=top_intent,
                confidence=conf,
                method="structured_input_hint" if (has_traffic_input or has_risk_input or has_anomaly_input) and top_score == 2.5 else "rule_based",
                is_follow_up=is_follow_up,
                sub_focus=sub_focus,
                matched_signals=signals[top_intent],
            )

        # Ambiguous case: optional lightweight LLM disambiguation if provider supplied
        if self.llm_provider is not None:
            try:
                cls_prompt = (
                    f"Classify this ROADGUARD user query into exactly one intent from {list(SUPPORTED_INTENTS)}.\n"
                    f"Reply strictly as JSON {{\"intent\": \"<one_of_intents>\"}}.\nQuery: {q}"
                )
                resp = self.llm_provider.generate(
                    [ChatMessage(role="user", content=cls_prompt)],
                    response_mime_type="application/json",
                )
                parsed = json.loads(resp.text.strip())
                cand = str(parsed.get("intent", "")).strip()
                if cand in SUPPORTED_INTENTS:
                    return IntentClassificationResult(
                        intent=cand,
                        confidence=0.80,
                        method="llm_disambiguated",
                        is_follow_up=is_follow_up,
                        sub_focus=sub_focus,
                        matched_signals=["llm_classifier"],
                    )
            except Exception:
                pass

        # Sensible deterministic fallback
        fallback_intent = top_intent if top_score > 0.0 else "general_road_safety"
        return IntentClassificationResult(
            intent=fallback_intent,
            confidence=0.60 if top_score > 0.0 else 0.50,
            method="rule_based",
            is_follow_up=is_follow_up,
            sub_focus=sub_focus,
            matched_signals=signals[fallback_intent] or ["default_fallback"],
        )
