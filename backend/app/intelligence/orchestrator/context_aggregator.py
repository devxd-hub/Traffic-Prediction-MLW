"""Structured Context Aggregation Separating Evidence, Predictions & Caveats (B29)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence


@dataclass
class AggregatedContextBundle:
    """Strictly compartmentalized evidence context sent to the LLM (zero ambiguous merging)."""

    intent: str
    measured_observations: List[Dict[str, Any]] = field(default_factory=list)
    ml_predictions: List[Dict[str, Any]] = field(default_factory=list)
    model_explanations: List[Dict[str, Any]] = field(default_factory=list)
    retrieved_context_text: str = ""
    citations: List[Dict[str, Any]] = field(default_factory=list)
    conversation_context: Optional[Dict[str, Any]] = None
    unavailable_or_missing: List[Dict[str, Any]] = field(default_factory=list)
    hypotheses_and_caveats: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_structured_prompt_text(self) -> str:
        """Render clean, labeled evidence blocks preserving strict epistemic boundaries."""
        blocks: List[str] = []

        if self.measured_observations:
            blocks.append(
                "### [A] MEASURED OBSERVATIONS & HISTORICAL RECORDS (Verified Data)\n"
                + json.dumps(self.measured_observations, indent=2, default=str)
            )
        if self.ml_predictions:
            blocks.append(
                "### [B] ML MODEL PREDICTIONS & ANOMALY SCORES (Model Estimates)\n"
                + json.dumps(self.ml_predictions, indent=2, default=str)
            )
        if self.model_explanations:
            blocks.append(
                "### [C] MODEL EXPLANATIONS (SHAP Feature Attributions — Non-Causal)\n"
                + json.dumps(self.model_explanations, indent=2, default=str)
            )
        if self.retrieved_context_text.strip():
            blocks.append(
                "### [D] RETRIEVED AUTHORITATIVE KNOWLEDGE FACTS (Cite Inline as [1], [2], ...)\n"
                + self.retrieved_context_text.strip()
            )
        if self.citations:
            cit_lines = [str(c.get("formatted_reference", "")) for c in self.citations if c.get("formatted_reference")]
            if cit_lines:
                blocks.append("### [E] VERIFIED CITATIONS REGISTER\n" + "\n".join(cit_lines))
        if self.conversation_context:
            blocks.append(
                "### [F] PRIOR SESSION CONVERSATION CONTEXT (Reference Only)\n"
                + json.dumps(self.conversation_context, indent=2, default=str)
            )
        if self.unavailable_or_missing:
            blocks.append(
                "### [G] UNAVAILABLE DATA, BLOCKED MODELS & MISSING INPUTS (Do NOT Invent)\n"
                + json.dumps(self.unavailable_or_missing, indent=2, default=str)
            )
        if self.hypotheses_and_caveats:
            blocks.append(
                "### [H] HYPOTHESES, UNCERTAINTY & LIMITATION CAVEATS\n"
                + "\n".join(f"- {note}" for note in self.hypotheses_and_caveats)
            )

        return "\n\n".join(blocks)


def build_aggregated_context(
    *,
    intent: str,
    tool_outputs: Sequence[Mapping[str, Any]],
    anomaly_result: Optional[Mapping[str, Any]] = None,
    scenario_result: Optional[Mapping[str, Any]] = None,
    session_history: Optional[Mapping[str, Any]] = None,
    missing_inputs_notes: Optional[Sequence[str]] = None,
    is_hypothetical_scenario: bool = False,
) -> AggregatedContextBundle:
    """Partition heterogeneous outputs into strictly separated epistemic compartments."""
    bundle = AggregatedContextBundle(intent=intent)

    if is_hypothetical_scenario:
        bundle.hypotheses_and_caveats.append(
            "HYPOTHETICAL SCENARIO INPUT: User-provided scenario parameters represent hypothetical screening conditions, not live real-world telemetry."
        )

    for note in (missing_inputs_notes or ()):
        bundle.unavailable_or_missing.append({"source": "orchestrator_validation", "status": "MISSING_INPUT", "reason": str(note)})

    for res in tool_outputs:
        t_name = str(res.get("tool_name", "unknown"))
        status = str(res.get("status", ""))
        data = res.get("data") or {}
        warnings = list(res.get("warnings") or ())

        if status in ("UNAVAILABLE", "ERROR"):
            bundle.unavailable_or_missing.append({
                "tool_name": t_name,
                "status": status,
                "reason": res.get("reason") or res.get("error") or "Unavailable.",
            })
            continue

        if t_name == "get_traffic_forecast":
            bundle.ml_predictions.append({
                "domain": "traffic_forecasting",
                "model_name": data.get("model_name"),
                "model_version": data.get("model_version"),
                "dataset_id": data.get("dataset_id"),
                "sensor_id": data.get("sensor_id"),
                "road_id": data.get("road_id"),
                "forecast_horizon_minutes": data.get("forecast_horizon_minutes"),
                "predicted_value_mph": data.get("predicted_value"),
                "data_source": data.get("data_source"),
                "forecast_timestamp": data.get("forecast_timestamp"),
            })
            bundle.hypotheses_and_caveats.extend(warnings)

        elif t_name == "get_accident_risk":
            bundle.ml_predictions.append({
                "domain": "accident_risk",
                "model_name": data.get("model_name"),
                "model_version": data.get("model_version"),
                "predicted_class": data.get("predicted_class"),
                "relative_risk_score": data.get("relative_risk_score"),
                "risk_category": data.get("risk_category"),
                "decision_threshold": data.get("decision_threshold"),
                "calibration_status": data.get("calibration_status"),
            })
            bundle.hypotheses_and_caveats.extend(warnings)

        elif t_name == "get_risk_explanation":
            pred = data.get("prediction") or {}
            exp = data.get("explanation") or {}
            if pred:
                bundle.ml_predictions.append({
                    "domain": "accident_risk",
                    "model_name": pred.get("model_name"),
                    "model_version": pred.get("model_version"),
                    "relative_risk_score": pred.get("relative_risk_score"),
                    "risk_category": pred.get("risk_category"),
                    "calibration_status": pred.get("calibration_status"),
                })
            if exp:
                bundle.model_explanations.append(exp)
            bundle.hypotheses_and_caveats.extend(warnings)

        elif t_name == "get_historical_accidents":
            bundle.measured_observations.append({
                "domain": "historical_accidents",
                "scope": data.get("scope"),
                "source": data.get("source"),
                "records": data.get("records", []),
            })

        elif t_name == "get_road_details":
            bundle.measured_observations.append({
                "domain": "sensor_telemetry_metadata",
                "sensor_metadata": data.get("sensor_metadata"),
            })
            if data.get("road_geometry_status"):
                bundle.unavailable_or_missing.append({
                    "tool_name": "get_road_details",
                    "status": "UNAVAILABLE",
                    "reason": data["road_geometry_status"],
                })
            bundle.hypotheses_and_caveats.extend(warnings)

        elif t_name == "compare_road_segments":
            bundle.measured_observations.append({
                "domain": f"comparison_{data.get('domain')}",
                "compared": data.get("compared", []),
                "missing": data.get("missing", []),
            })
            bundle.hypotheses_and_caveats.extend(warnings)

        elif t_name == "search_safety_guidelines":
            if data.get("context_text"):
                bundle.retrieved_context_text = (
                    f"{bundle.retrieved_context_text}\n\n{data['context_text']}".strip()
                    if bundle.retrieved_context_text
                    else str(data["context_text"])
                )
            for cit in data.get("citations") or []:
                if cit not in bundle.citations:
                    bundle.citations.append(cit)
            if int(data.get("total_hits", 0)) == 0:
                bundle.unavailable_or_missing.append({
                    "tool_name": "search_safety_guidelines",
                    "status": "INSUFFICIENT_RETRIEVAL",
                    "reason": f"No knowledge chunks exceeded threshold for query '{data.get('query')}'.",
                })

        elif t_name == "generate_risk_report":
            rp = data.get("risk_prediction")
            if rp:
                bundle.ml_predictions.append({"domain": "accident_risk_report", **rp})
            if data.get("shap_explanation"):
                bundle.model_explanations.append(data["shap_explanation"])
            city_ctx = data.get("city_historical_context") or {}
            if city_ctx.get("status") == "OK":
                bundle.measured_observations.append({"domain": "historical_accidents", **city_ctx.get("data", {})})
            g_ctx = data.get("safety_guidelines_context") or {}
            if g_ctx.get("status") == "OK":
                g_data = g_ctx.get("data") or {}
                if g_data.get("context_text"):
                    bundle.retrieved_context_text = (
                        f"{bundle.retrieved_context_text}\n\n{g_data['context_text']}".strip()
                        if bundle.retrieved_context_text
                        else str(g_data["context_text"])
                    )
                for cit in g_data.get("citations") or []:
                    if cit not in bundle.citations:
                        bundle.citations.append(cit)
            bundle.hypotheses_and_caveats.extend(data.get("disclaimers") or [])

    if anomaly_result:
        if anomaly_result.get("event"):
            bundle.ml_predictions.append({
                "domain": "anomaly_detection",
                **anomaly_result["event"],
            })
        if anomaly_result.get("explanation"):
            bundle.model_explanations.append(anomaly_result["explanation"])
        if anomaly_result.get("error"):
            bundle.unavailable_or_missing.append({
                "source": "anomaly_detection",
                "status": "ERROR_OR_OUTAGE",
                "reason": anomaly_result["error"],
            })
        bundle.hypotheses_and_caveats.append(
            "Anomaly detections reflect unsupervised statistical speed/change deviations; zero incident labels exist on METR-LA/PEMS-BAY (never claim confirmed crash/accident)."
        )

    if scenario_result:
        bundle.ml_predictions.append({
            "domain": f"scenario_simulation_{scenario_result.get('domain')}",
            "model_name": scenario_result.get("model_name"),
            "model_version": scenario_result.get("model_version"),
            "baseline_prediction": scenario_result.get("baseline_prediction"),
            "scenario_prediction": scenario_result.get("scenario_prediction"),
            "absolute_difference": scenario_result.get("absolute_difference"),
            "percentage_difference": scenario_result.get("percentage_difference"),
            "metric_name": scenario_result.get("metric_name"),
            "metric_unit": scenario_result.get("metric_unit"),
            "feature_changes": scenario_result.get("feature_changes"),
        })
        if scenario_result.get("baseline_explanation") or scenario_result.get("scenario_explanation"):
            bundle.model_explanations.append({
                "baseline_explanation": scenario_result.get("baseline_explanation"),
                "scenario_explanation": scenario_result.get("scenario_explanation"),
            })
        if scenario_result.get("supporting_knowledge_context"):
            sk_txt = str(scenario_result["supporting_knowledge_context"])
            bundle.retrieved_context_text = (
                f"{bundle.retrieved_context_text}\n\n{sk_txt}".strip()
                if bundle.retrieved_context_text
                else sk_txt
            )
        for cit in scenario_result.get("citations") or []:
            if cit not in bundle.citations:
                bundle.citations.append(cit)
        bundle.hypotheses_and_caveats.extend(scenario_result.get("uncertainty_and_limitations") or [])

    if session_history and session_history.get("turn_count", 0) > 0:
        bundle.conversation_context = dict(session_history)

    # Deduplicate caveats cleanly preserving order
    bundle.hypotheses_and_caveats = list(dict.fromkeys(c for c in bundle.hypotheses_and_caveats if c))
    return bundle
