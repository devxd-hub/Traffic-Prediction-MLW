"""Structured Multi-Domain AI Report Generator (B38)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence
import uuid

from backend.app.intelligence.scenario_engine import ScenarioSimulationResult
from backend.app.rag.citations import Citation

SUPPORTED_REPORT_TYPES = (
    "traffic_forecasting",
    "accident_risk",
    "anomaly_detection",
    "scenario_comparison",
    "general_road_safety",
)


@dataclass
class GeneratedReport:
    """Reusable structured report serializable cleanly to JSON and Markdown."""

    report_id: str
    report_type: str
    title: str
    generated_at_utc: str
    model_name: Optional[str]
    model_version: Optional[str]
    prediction_identifier: Optional[str]
    sections: Dict[str, Any]
    citations: List[Dict[str, Any]] = field(default_factory=list)
    source_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def to_markdown(self) -> str:
        lines: List[str] = [
            f"# {self.title}",
            "",
            f"- **Report ID:** `{self.report_id}`",
            f"- **Report Type:** `{self.report_type}`",
            f"- **Generated At (UTC):** `{self.generated_at_utc}`",
            f"- **Model:** `{self.model_name or 'N/A (Knowledge Retrieval Only)'}` | **Version:** `{self.model_version or 'N/A'}`",
            f"- **Prediction / Event Identifier:** `{self.prediction_identifier or 'N/A'}`",
            "",
        ]

        section_order = (
            ("overview", "1. Overview"),
            ("road_or_segment_details", "2. Road / Sensor Details"),
            ("prediction_results", "3. Prediction / Detection Results"),
            ("risk_indicators", "4. Risk Indicators & Deltas"),
            ("model_explanation", "5. Model Explanation (SHAP — Non-Causal)"),
            ("supporting_knowledge", "6. Supporting Knowledge"),
            ("limitations", "7. Limitations & Uncertainty"),
        )
        for key, heading in section_order:
            val = self.sections.get(key)
            lines.append(f"## {heading}")
            if val is None or (isinstance(val, (dict, list, str)) and not val):
                lines.append("`UNAVAILABLE`: Required structured data or section input was not provided.")
            elif isinstance(val, str):
                lines.append(val)
            elif isinstance(val, list):
                for item in val:
                    lines.append(f"- {item}")
            else:
                lines.append("```json")
                lines.append(json.dumps(val, indent=2, default=str))
                lines.append("```")
            lines.append("")

        lines.append("## 8. Citations & Source Traceability")
        if self.citations:
            for c in self.citations:
                lines.append(f"- {c.get('formatted_reference', '')}")
        else:
            lines.append("`UNAVAILABLE`: No authoritative RAG citations were attached to this report.")
        lines.append("")
        return "\n".join(lines)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _format_citations_list(citations: Optional[Sequence[Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for c in (citations or ()):
        if isinstance(c, Citation):
            out.append(c.to_dict())
        elif isinstance(c, Mapping):
            out.append(dict(c))
    return out


def generate_traffic_forecast_report(
    prediction: Mapping[str, Any],
    *,
    explanation: Optional[Mapping[str, Any]] = None,
    sensor_metadata: Optional[Mapping[str, Any]] = None,
    supporting_knowledge: Optional[str] = None,
    citations: Optional[Sequence[Any]] = None,
) -> GeneratedReport:
    pred = dict(prediction)
    road_details = (
        dict(sensor_metadata)
        if sensor_metadata
        else {
            "dataset_id": pred.get("dataset_id"),
            "sensor_id": pred.get("sensor_id"),
            "road_id": pred.get("road_id"),
            "road_geometry_status": "UNAVAILABLE (0/532 sensor coordinates geocoded; OSMnx blocked in A14-A16)",
        }
    )
    return GeneratedReport(
        report_id=str(uuid.uuid4()),
        report_type="traffic_forecasting",
        title=f"ROADGUARD Traffic Speed Forecast Report — Sensor {pred.get('sensor_id', 'UNKNOWN')}",
        generated_at_utc=_utc_now(),
        model_name=pred.get("model_name"),
        model_version=pred.get("model_version"),
        prediction_identifier=pred.get("prediction_id"),
        sections={
            "overview": (
                f"Short-term {pred.get('forecast_horizon_minutes')}m speed forecast on `{pred.get('dataset_id')}` "
                f"sensor `{pred.get('sensor_id')}` (`{pred.get('predicted_value')} {pred.get('target_unit', 'mph')}`)."
            ),
            "road_or_segment_details": road_details,
            "prediction_results": pred,
            "risk_indicators": {
                "forecast_horizon_minutes": pred.get("forecast_horizon_minutes"),
                "predicted_speed_mph": pred.get("predicted_value"),
                "prediction_status": pred.get("prediction_status"),
            },
            "model_explanation": dict(explanation) if explanation else None,
            "supporting_knowledge": supporting_knowledge,
            "limitations": [
                "Sensor-level prediction only (`road_id=None`, `0/532` sensors geocoded).",
                "Graph WaveNet / DCRNN / STGCN remain BLOCKED (A21).",
            ],
        },
        citations=_format_citations_list(citations),
        source_metadata={"domain": "traffic_forecasting", "dataset_id": pred.get("dataset_id")},
    )


def generate_accident_risk_report(
    prediction: Mapping[str, Any],
    *,
    explanation: Optional[Mapping[str, Any]] = None,
    historical_city_context: Optional[Mapping[str, Any]] = None,
    supporting_knowledge: Optional[str] = None,
    citations: Optional[Sequence[Any]] = None,
) -> GeneratedReport:
    pred = dict(prediction)
    return GeneratedReport(
        report_id=str(uuid.uuid4()),
        report_type="accident_risk",
        title="ROADGUARD Scenario-Based Accident Risk Report",
        generated_at_utc=_utc_now(),
        model_name=pred.get("model_name"),
        model_version=pred.get("model_version"),
        prediction_identifier=pred.get("prediction_id"),
        sections={
            "overview": (
                f"Relative scenario risk evaluation producing score `{pred.get('relative_risk_score')}` "
                f"(`{pred.get('risk_category')}`, `predicted_class={pred.get('predicted_class')}`, calibration=`{pred.get('calibration_status')}`)."
            ),
            "road_or_segment_details": historical_city_context
            or {
                "road_or_geographical_identifier": pred.get("road_or_geographical_identifier"),
                "status": "UNAVAILABLE (Trained on synthetic Kaggle scenario snapshot lacking road/GPS coordinates)",
            },
            "prediction_results": pred,
            "risk_indicators": {
                "relative_risk_score": pred.get("relative_risk_score"),
                "risk_category": pred.get("risk_category"),
                "decision_threshold": pred.get("decision_threshold"),
                "calibration_status": pred.get("calibration_status"),
            },
            "model_explanation": dict(explanation) if explanation else None,
            "supporting_knowledge": supporting_knowledge,
            "limitations": list(pred.get("warnings") or [
                "Output is NOT_CALIBRATED relative propensity, never true real-world crash probability.",
                "SHAP attributions reflect statistical sensitivity, not causality.",
            ]),
        },
        citations=_format_citations_list(citations),
        source_metadata={"domain": "accident_risk", "calibration_status": pred.get("calibration_status")},
    )


def generate_anomaly_report(
    anomaly_event: Mapping[str, Any],
    *,
    explanation: Optional[Mapping[str, Any]] = None,
    supporting_knowledge: Optional[str] = None,
    citations: Optional[Sequence[Any]] = None,
) -> GeneratedReport:
    ev = dict(anomaly_event)
    return GeneratedReport(
        report_id=str(uuid.uuid4()),
        report_type="anomaly_detection",
        title=f"ROADGUARD Traffic Anomaly Report — Sensor {ev.get('sensor_id', 'UNKNOWN')}",
        generated_at_utc=_utc_now(),
        model_name=ev.get("model_name"),
        model_version=ev.get("model_version"),
        prediction_identifier=ev.get("event_id"),
        sections={
            "overview": (
                f"Unsupervised traffic deviation assessment on `{ev.get('dataset_id')}` sensor `{ev.get('sensor_id')}`: "
                f"status=`{ev.get('detection_status')}`, score=`{ev.get('anomaly_score')}` vs threshold=`{ev.get('detection_threshold')}`."
            ),
            "road_or_segment_details": {
                "dataset_id": ev.get("dataset_id"),
                "sensor_id": ev.get("sensor_id"),
                "road_segment_id": ev.get("road_segment_id"),
                "road_geometry_status": "UNAVAILABLE (0/532 sensor coordinates geocoded)",
            },
            "prediction_results": ev,
            "risk_indicators": {
                "anomaly_score": ev.get("anomaly_score"),
                "detection_threshold": ev.get("detection_threshold"),
                "detection_status": ev.get("detection_status"),
                "observed_speed_mph": (ev.get("traffic_observation") or {}).get("traffic_speed_mph"),
            },
            "model_explanation": dict(explanation) if explanation else None,
            "supporting_knowledge": supporting_knowledge,
            "limitations": list(ev.get("warnings") or [
                "Unsupervised statistical deviation score only; zero incident labels exist on METR-LA/PEMS-BAY (never confirms an accident).",
            ]),
        },
        citations=_format_citations_list(citations),
        source_metadata={"domain": "anomaly_detection", "dataset_id": ev.get("dataset_id")},
    )


def generate_scenario_comparison_report(
    sim: ScenarioSimulationResult,
) -> GeneratedReport:
    sc_type = sim.scenario_config.get("scenario_type", "scenario")
    b_id = sim.baseline_prediction.get("prediction_id")
    s_id = sim.scenario_prediction.get("prediction_id")
    return GeneratedReport(
        report_id=str(uuid.uuid4()),
        report_type="scenario_comparison",
        title=f"ROADGUARD Counterfactual Scenario Comparison — {sc_type} ({sim.domain})",
        generated_at_utc=_utc_now(),
        model_name=sim.model_name,
        model_version=sim.model_version,
        prediction_identifier=f"baseline={b_id};scenario={s_id}",
        sections={
            "overview": (
                f"Hypothetical `{sc_type}` simulation on `{sim.domain}` using `{sim.model_name}` (`{sim.model_version}`). "
                f"Metric `{sim.metric_name}` shifted by `{sim.absolute_difference:+}` ({sim.percentage_difference if sim.percentage_difference is not None else 'N/A'}%)."
            ),
            "road_or_segment_details": {
                "domain": sim.domain,
                "baseline_observation_snapshot": sim.baseline_observation,
                "modified_hypothetical_input": sim.modified_hypothetical_input,
                "feature_changes": [c.to_dict() for c in sim.feature_changes],
            },
            "prediction_results": {
                "baseline_prediction": sim.baseline_prediction,
                "scenario_prediction": sim.scenario_prediction,
            },
            "risk_indicators": {
                "metric_name": sim.metric_name,
                "metric_unit": sim.metric_unit,
                "absolute_difference": sim.absolute_difference,
                "percentage_difference": sim.percentage_difference,
                "is_hypothetical_simulation": True,
            },
            "model_explanation": {
                "baseline_explanation": sim.baseline_explanation,
                "scenario_explanation": sim.scenario_explanation,
            }
            if (sim.baseline_explanation or sim.scenario_explanation)
            else None,
            "supporting_knowledge": sim.supporting_knowledge_context or None,
            "limitations": list(sim.uncertainty_and_limitations),
        },
        citations=list(sim.citations),
        source_metadata={"domain": sim.domain, "scenario_type": sc_type, "is_hypothetical_simulation": True},
    )


def generate_general_knowledge_report(
    query: str,
    *,
    synthesized_answer: str,
    supporting_knowledge: str,
    citations: Sequence[Any],
    limitations: Optional[Sequence[str]] = None,
    llm_model_name: Optional[str] = None,
) -> GeneratedReport:
    return GeneratedReport(
        report_id=str(uuid.uuid4()),
        report_type="general_road_safety",
        title="ROADGUARD Road Safety Knowledge & Guidance Report",
        generated_at_utc=_utc_now(),
        model_name=llm_model_name or "KnowledgeRetriever(HybridRRF)",
        model_version="B8-B20/hybrid_rrf",
        prediction_identifier=None,
        sections={
            "overview": f"**Query:** {query}\n\n{synthesized_answer}",
            "road_or_segment_details": "NOT APPLICABLE (General knowledge synthesis query; no specific road segment predictions run).",
            "prediction_results": "NOT APPLICABLE (No ML model prediction executed).",
            "risk_indicators": "NOT APPLICABLE",
            "model_explanation": None,
            "supporting_knowledge": supporting_knowledge or None,
            "limitations": list(limitations or [
                "Grounded strictly in ingested ROADGUARD corpus (MV Act 1988/2019, NHAI audit manual, WHO reports, research & docs/ml); uncollected MoRTH/CMVR/IRC texts remain outside scope.",
            ]),
        },
        citations=_format_citations_list(citations),
        source_metadata={"domain": "rag_knowledge", "query": query},
    )
