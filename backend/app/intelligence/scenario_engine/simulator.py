"""Scenario Prediction, Comparison & Knowledge-Grounded Explanation (B35–B37)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence

from backend.app.explainability import RoadguardExplainer, standardize_explanation
from backend.app.ml.accident_risk.inference import AccidentRiskRequest
from backend.app.ml.traffic.inference import ForecastRequest, TrafficForecastEngine
from backend.app.llm.tools.registry import retrieve_guidelines_with_chunks
from training.ml_runner import _build_risk_engine

from .modifier import apply_scenario_modifications
from .schemas import FeatureChangeRecord, ScenarioDefinition, ScenarioValidationError


@dataclass(frozen=True)
class ScenarioSimulationResult:
    """Complete B33-B37 audit bundle strictly separating observation, modification, prediction & evidence."""

    scenario_config: Dict[str, Any]
    domain: str
    model_name: str
    model_version: str
    baseline_observation: Dict[str, Any]
    modified_hypothetical_input: Dict[str, Any]
    feature_changes: List[FeatureChangeRecord]
    baseline_prediction: Dict[str, Any]
    scenario_prediction: Dict[str, Any]
    absolute_difference: float
    percentage_difference: Optional[float]
    metric_name: str
    metric_unit: str
    baseline_explanation: Optional[Dict[str, Any]]
    scenario_explanation: Optional[Dict[str, Any]]
    supporting_knowledge_context: str = ""
    citations: List[Dict[str, Any]] = field(default_factory=list)
    uncertainty_and_limitations: List[str] = field(default_factory=list)
    generated_at_utc: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["feature_changes"] = [c.to_dict() for c in self.feature_changes]
        return d


def _safe_pct_diff(base_val: float, scen_val: float) -> Optional[float]:
    if abs(base_val) < 1e-9:
        return None
    return round(((scen_val - base_val) / base_val) * 100.0, 4)


def run_scenario_simulation(
    baseline_input: Mapping[str, Any],
    scenario: ScenarioDefinition,
    *,
    include_explanation: bool = True,
    include_knowledge: bool = True,
    knowledge_top_k: int = 3,
) -> ScenarioSimulationResult:
    """Execute B34-B37 end-to-end: modify -> predict baseline & scenario -> compare -> explain."""
    modified_input, changes, sc_cfg = apply_scenario_modifications(baseline_input, scenario)
    base_exp_dict: Optional[Dict[str, Any]] = None
    scen_exp_dict: Optional[Dict[str, Any]] = None
    limitations: List[str] = [
        "HYPOTHETICAL SIMULATION: Scenario inputs represent controlled synthetic perturbations; predicted delta is NOT a guarantee of real-world outcome.",
    ]

    if scenario.domain == "accident_risk":
        model_id = scenario.model_id or "logistic_regression"
        engine = _build_risk_engine(model_id, None)
        req_b = AccidentRiskRequest.from_mapping(
            {k: v for k, v in baseline_input.items() if k in AccidentRiskRequest.__dataclass_fields__}
        )
        req_s = AccidentRiskRequest.from_mapping(
            {k: v for k, v in modified_input.items() if k in AccidentRiskRequest.__dataclass_fields__}
        )

        if include_explanation:
            explainer = RoadguardExplainer()
            p_b, e_b = explainer.explain_risk_local(req_b, model_id=model_id, top_k=5)
            p_s, e_s = explainer.explain_risk_local(req_s, model_id=model_id, top_k=5)
            base_exp_dict = standardize_explanation(e_b, top_k=5, prediction_reference=p_b.to_dict()).to_rag_summary()
            scen_exp_dict = standardize_explanation(e_s, top_k=5, prediction_reference=p_s.to_dict()).to_rag_summary()
        else:
            p_b = engine.predict(req_b)
            p_s = engine.predict(req_s)

        base_pred_dict = p_b.to_dict()
        scen_pred_dict = p_s.to_dict()
        b_val = float(p_b.relative_risk_score)
        s_val = float(p_s.relative_risk_score)
        abs_diff = round(s_val - b_val, 6)
        pct_diff = _safe_pct_diff(b_val, s_val)
        metric_name = "relative_risk_score"
        metric_unit = "uncalibrated_score_0_to_1"
        model_name = p_b.model_name
        model_version = p_b.model_version
        limitations.extend([
            f"Calibration Status: {p_b.calibration_status}. Scores are relative propensity rankings, never calibrated crash probabilities.",
            "SHAP attributions measure model input sensitivity on synthetic Kaggle data, not real-world causality.",
        ])
        kb_query = f"{scenario.scenario_type.replace('_', ' ')} road accident risk speed traffic rules"

    else:
        # traffic_forecasting domain
        ds_id = str(baseline_input.get("dataset_id", "metr_la"))
        sid = str(baseline_input.get("sensor_id", ""))
        horizon = int(baseline_input.get("forecast_horizon_minutes", 15))
        req_b = ForecastRequest(
            dataset_id=ds_id,
            sensor_id=sid,
            forecast_horizon_minutes=horizon,
            historical_observations=baseline_input["historical_observations"],
        )
        req_s = ForecastRequest(
            dataset_id=ds_id,
            sensor_id=sid,
            forecast_horizon_minutes=horizon,
            historical_observations=modified_input["historical_observations"],
        )

        if include_explanation:
            explainer = RoadguardExplainer()
            p_b, e_b = explainer.explain_traffic_local(req_b, top_k=5)
            p_s, e_s = explainer.explain_traffic_local(req_s, top_k=5)
            base_exp_dict = standardize_explanation(e_b, top_k=5, prediction_reference=p_b.to_dict()).to_rag_summary()
            scen_exp_dict = standardize_explanation(e_s, top_k=5, prediction_reference=p_s.to_dict()).to_rag_summary()
        else:
            t_eng = TrafficForecastEngine(supported_horizons=(15, 30, 60))
            p_b = t_eng.predict(req_b)
            p_s = t_eng.predict(req_s)

        base_pred_dict = p_b.to_dict()
        scen_pred_dict = p_s.to_dict()
        b_val = float(p_b.predicted_value)
        s_val = float(p_s.predicted_value)
        abs_diff = round(s_val - b_val, 4)
        pct_diff = _safe_pct_diff(b_val, s_val)
        metric_name = f"predicted_speed_{horizon}m"
        metric_unit = "mph"
        model_name = p_b.model_name
        model_version = p_b.model_version
        limitations.extend([
            "Sensor-level XGBoost forecast (road_id=None; 0/532 sensor coordinates geocoded; Graph WaveNet BLOCKED).",
            "Does not account for exogenous weather or downstream corridor shockwaves beyond single-sensor lags.",
        ])
        kb_query = f"highway speed reduction traffic management {scenario.scenario_type.replace('_', ' ')}"

    kb_text = ""
    cits_dicts: List[Dict[str, Any]] = []
    if include_knowledge:
        try:
            ctx_bundle, cits, _ = retrieve_guidelines_with_chunks(kb_query, top_k=knowledge_top_k)
            kb_text = ctx_bundle.formatted_context
            cits_dicts = [c.to_dict() for c in cits]
        except Exception as exc:
            limitations.append(f"Supporting knowledge retrieval unavailable: {exc}")

    return ScenarioSimulationResult(
        scenario_config=sc_cfg,
        domain=scenario.domain,
        model_name=model_name,
        model_version=model_version,
        baseline_observation=dict(baseline_input),
        modified_hypothetical_input=modified_input,
        feature_changes=changes,
        baseline_prediction=base_pred_dict,
        scenario_prediction=scen_pred_dict,
        absolute_difference=abs_diff,
        percentage_difference=pct_diff,
        metric_name=metric_name,
        metric_unit=metric_unit,
        baseline_explanation=base_exp_dict,
        scenario_explanation=scen_exp_dict,
        supporting_knowledge_context=kb_text,
        citations=cits_dicts,
        uncertainty_and_limitations=limitations,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
    )
