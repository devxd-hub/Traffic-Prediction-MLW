"""End-to-End ROADGUARD AI Orchestration Pipeline (B30–B31)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from backend.app.explainability import RoadguardExplainer, standardize_explanation
from backend.app.llm.provider import (
    ChatMessage,
    GeminiLLMProvider,
    LLMProvider,
    LLMProviderError,
    ROADGUARD_SYSTEM_PROMPT,
    ResponseValidationResult,
    build_prompt_messages,
    validate_llm_response,
)
from backend.app.intelligence.report_generator import (
    ReportValidationResult,
    generate_accident_risk_report,
    generate_anomaly_report,
    generate_general_knowledge_report,
    generate_scenario_comparison_report,
    generate_traffic_forecast_report,
    validate_generated_report,
)
from backend.app.intelligence.scenario_engine import (
    ScenarioDefinition,
    ScenarioSimulationResult,
    ScenarioUnsupportedError,
    ScenarioValidationError,
    run_scenario_simulation,
)
from backend.app.llm.tools import execute_validated_tool
from backend.app.llm.tools.registry import CITY_RISK_CSV, SENSOR_INVENTORY_CSV, retrieve_guidelines_with_chunks
from backend.app.ml.anomaly.events import AnomalyEventService
from backend.app.ml.anomaly.features import ANOMALY_FEATURE_NAMES, AnomalyBaselineStats, build_anomaly_feature_slice
from backend.app.ml.traffic.forecasting_config import ForecastingConfig
from backend.app.ml.traffic.forecasting_data import load_prepared_splits
from backend.app.rag.citations import Citation, CitationValidationResult, format_citations_block, validate_citations
from backend.app.rag.ingestion.sources import DEFAULT_KNOWLEDGE_DIR
from training.ml_runner import _compute_features_from_observation_window

from .context_aggregator import AggregatedContextBundle, build_aggregated_context
from .intents import IntentClassificationResult, IntentClassifier
from .session_memory import ConversationSession, SessionContextStore

_SENSOR_ID_RE = re.compile(r"\b(\d{6})\b")


@dataclass(frozen=True)
class OrchestrationResult:
    """Complete auditable output from RoadguardOrchestrator.handle_query()."""

    status: str  # OK | PROVIDER_ERROR | VALIDATION_FAILED
    session_id: str
    query: str
    intent_result: IntentClassificationResult
    tools_selected: List[str]
    tool_outputs: List[Dict[str, Any]]
    anomaly_output: Optional[Dict[str, Any]]
    aggregated_context: AggregatedContextBundle
    answer_text: str
    citations: List[Dict[str, Any]]
    response_validation: Optional[ResponseValidationResult]
    citation_validation: Optional[CitationValidationResult]
    model_name: str
    provider: str
    error: Optional[str] = None
    scenario_result: Optional[Dict[str, Any]] = None
    generated_report: Optional[Dict[str, Any]] = None
    report_validation: Optional[ReportValidationResult] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "session_id": self.session_id,
            "query": self.query,
            "intent_result": self.intent_result.to_dict(),
            "tools_selected": list(self.tools_selected),
            "tool_outputs": list(self.tool_outputs),
            "anomaly_output": self.anomaly_output,
            "scenario_result": self.scenario_result,
            "generated_report": self.generated_report,
            "report_validation": self.report_validation.to_dict() if self.report_validation else None,
            "aggregated_context": self.aggregated_context.to_dict(),
            "answer_text": self.answer_text,
            "citations": list(self.citations),
            "response_validation": self.response_validation.to_dict() if self.response_validation else None,
            "citation_validation": self.citation_validation.to_dict() if self.citation_validation else None,
            "model_name": self.model_name,
            "provider": self.provider,
            "error": self.error,
        }


def _known_cities() -> List[str]:
    if not CITY_RISK_CSV.exists():
        return []
    try:
        return [str(x) for x in pd.read_csv(CITY_RISK_CSV)["City"].dropna().tolist()]
    except Exception:
        return []


def _extract_entities_from_query(query: str) -> Dict[str, Any]:
    sensors = _SENSOR_ID_RE.findall(query)
    q_low = query.lower()
    cities = [c for c in _known_cities() if re.search(rf"\b{re.escape(c.lower())}\b", q_low)]
    dataset = "pems_bay" if "pems" in q_low else "metr_la"
    if sensors and SENSOR_INVENTORY_CSV.exists():
        try:
            df = pd.read_csv(SENSOR_INVENTORY_CSV, dtype={"dataset_id": str, "sensor_id": str})
            hit = df[df["sensor_id"] == sensors[0]]
            if not hit.empty:
                dataset = str(hit.iloc[0]["dataset_id"])
        except Exception:
            pass
    horizon = 60 if re.search(r"\b60\s*(m|min|minute)", q_low) else (30 if re.search(r"\b30\s*(m|min|minute)", q_low) else 15)
    return {
        "sensors": list(dict.fromkeys(sensors)),
        "cities": list(dict.fromkeys(cities)),
        "dataset_id": dataset,
        "horizon_minutes": horizon,
    }


def _run_anomaly_detection_and_explanation(
    *,
    dataset_id: str,
    sensor_id: Optional[str] = None,
    test_index: int = 0,
    anomaly_observations: Optional[Sequence[Mapping[str, Any]]] = None,
    feature_vector: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Reuse A30/A32 AnomalyEventService + A33/A36 RoadguardExplainer without logic duplication."""
    cfg = ForecastingConfig()
    spec = cfg.dataset_specs[dataset_id]
    svc = AnomalyEventService(dataset_id=dataset_id, model_id="isolation_forest")
    bundle = svc.load()
    stats = bundle["baseline_stats"]

    if anomaly_observations is not None:
        sid = sensor_id or str(stats.sensor_ids[0])
        feat_mat, obs_spd, exp_spd, clean_chg, last_ts = _compute_features_from_observation_window(
            dataset=dataset_id,
            sensor_id=sid,
            observations=anomaly_observations,
            stats=stats,
            zero_is_outage=spec.zero_is_missing,
        )
        events = svc.score_and_format_events(
            feature_matrix=None if obs_spd <= 0.0 else feat_mat,
            sensor_ids=[sid],
            timestamps=[last_ts],
            observed_speeds_mph=[obs_spd],
            expected_baseline_speeds_mph=[exp_spd],
            clean_speed_changes_mph=[clean_chg],
        )
        ev = events[0]
        feat_1d = feat_mat[0]
    elif feature_vector is not None:
        sid = sensor_id or str(stats.sensor_ids[0])
        feat_1d = np.asarray(feature_vector, dtype=np.float32).reshape(-1)
        obs_spd = float((feat_1d[0] * stats.raw_stds[0]) + stats.raw_means[0])
        events = svc.score_and_format_events(
            feature_matrix=feat_1d.reshape(1, -1),
            sensor_ids=[sid],
            timestamps=[pd.Timestamp.now(tz="UTC")],
            observed_speeds_mph=[max(obs_spd, 0.1)],
        )
        ev = events[0]
    else:
        # Held-out test slice at test_index for verified sensor_id
        panel, splits, _ = load_prepared_splits(dataset_id, cfg)
        sid = sensor_id or str(panel.sensor_ids[0])
        s_idx = panel.sensor_ids.index(sid) if sid in panel.sensor_ids else 0
        sid = str(panel.sensor_ids[s_idx])
        abs_idx = min(splits.val_end + int(test_index), splits.total_timestamps - 1)
        feat_sl, _, clean_tr = build_anomaly_feature_slice(
            panel, abs_idx, abs_idx + 1, stats, spec.sampling_interval_minutes, spec.zero_is_missing
        )
        feat_1d = feat_sl[0, s_idx, :]
        spd = float(panel.data[abs_idx, s_idx, panel.speed_index])
        chg = float((feat_1d[1] * stats.raw_stds[1]) + stats.raw_means[1]) if clean_tr[0, s_idx] else None
        events = svc.score_and_format_events(
            feature_matrix=feat_1d.reshape(1, -1),
            sensor_ids=[sid],
            timestamps=[pd.Timestamp(panel.timestamps[abs_idx])],
            observed_speeds_mph=[spd],
            clean_speed_changes_mph=[chg],
        )
        ev = events[0]

    ev_dict = ev.to_dict()
    exp_summary: Optional[Dict[str, Any]] = None
    exp_err: Optional[str] = None
    if ev.detection_status != "SENSOR_OUTAGE_EXCLUDED":
        try:
            explainer = RoadguardExplainer()
            local_exp = explainer.explain_anomaly_local(ev, feat_1d.tolist(), top_k=5)
            std = standardize_explanation(local_exp, top_k=5, prediction_reference=ev_dict)
            exp_summary = std.to_rag_summary()
        except Exception as exc:
            exp_err = str(exc)

    return {"event": ev_dict, "explanation": exp_summary, "error": exp_err}


class RoadguardOrchestrator:
    """Unified ROADGUARD AI Entry Point integrating Intent, Context, Tools, RAG, Validation & Session Memory."""

    def __init__(
        self,
        *,
        provider: Optional[LLMProvider] = None,
        session_store: Optional[SessionContextStore] = None,
    ) -> None:
        self.provider = provider or GeminiLLMProvider()
        self.session_store = session_store or SessionContextStore()
        self.intent_classifier = IntentClassifier(llm_provider=self.provider)

    def handle_query(
        self,
        user_query: str,
        *,
        session_id: Optional[str] = None,
        traffic_input: Optional[Mapping[str, Any]] = None,
        risk_input: Optional[Mapping[str, Any]] = None,
        anomaly_input: Optional[Mapping[str, Any]] = None,
        scenario_input: Optional[Mapping[str, Any]] = None,
        identifiers: Optional[Sequence[str]] = None,
        location_name: Optional[str] = None,
        test_index: int = 0,
        expect_json: bool = False,
        generate_report: bool = False,
    ) -> OrchestrationResult:
        """Execute full 10-step ROADGUARD B28-B39 pipeline for a user query."""
        session = self.session_store.get_or_create(session_id)
        entities = _extract_entities_from_query(user_query)

        for sid in entities["sensors"]:
            session.record_sensor(sid)
        for city in entities["cities"]:
            session.record_city(city)
        if location_name:
            session.record_city(location_name)

        # 1. Intent classification (B28)
        intent_res = self.intent_classifier.classify(
            user_query,
            has_traffic_input=traffic_input is not None,
            has_risk_input=risk_input is not None,
            has_anomaly_input=anomaly_input is not None,
            previous_intent=session.last_intent,
        )
        intent = intent_res.intent
        sub_focus = intent_res.sub_focus

        # 2. Identify & execute strictly relevant tools (avoid calling unnecessary tools)
        tools_selected: List[str] = []
        tool_outputs: List[Dict[str, Any]] = []
        anomaly_output: Optional[Dict[str, Any]] = None
        scenario_sim_obj: Optional[ScenarioSimulationResult] = None
        scenario_res_dict: Optional[Dict[str, Any]] = None
        backing_chunks: List[Any] = []
        rag_embedding_svc: Optional[Any] = None
        missing_notes: List[str] = []
        is_hypothetical = bool(risk_input or scenario_input)

        if intent_res.is_follow_up and sub_focus == "previous_result":
            # Follow-up question answered strictly from isolated session memory
            if not session.turns:
                missing_notes.append(
                    "No prior prediction or comparison exists in this conversation session yet."
                )
        elif intent == "traffic_prediction":
            if "weather" in user_query.lower():
                tools_selected.append("get_weather_conditions")
                tool_outputs.append(execute_validated_tool("get_weather_conditions", {"location": location_name or "requested corridor"}))

            req_sensor = (
                (traffic_input or {}).get("sensor_id")
                or (entities["sensors"][0] if entities["sensors"] else None)
                or (session.discussed_sensors[-1] if session.discussed_sensors else None)
            )
            req_model = "graph_wavenet" if "graph wavenet" in user_query.lower() or "graph_wavenet" in user_query.lower() else str((traffic_input or {}).get("model", "xgboost"))
            fc_args: Dict[str, Any] = {
                "dataset_id": str((traffic_input or {}).get("dataset_id", entities["dataset_id"])),
                "model": req_model,
                "horizon_minutes": int((traffic_input or {}).get("horizon_minutes", entities["horizon_minutes"])),
                "test_index": int((traffic_input or {}).get("test_index", test_index)),
            }
            if req_sensor:
                fc_args["sensor_id"] = req_sensor
            if traffic_input and "historical_observations" in traffic_input:
                fc_args["historical_observations"] = list(traffic_input["historical_observations"])

            tools_selected.append("get_traffic_forecast")
            res_fc = execute_validated_tool("get_traffic_forecast", fc_args)
            tool_outputs.append(res_fc)
            if res_fc["status"] == "OK":
                session.last_traffic_prediction = res_fc["data"]
                session.record_sensor(res_fc["data"].get("sensor_id"))

        elif intent == "road_risk_explanation":
            if sub_focus == "anomaly_explanation":
                # Anomaly observation + TreeSHAP explanation
                a_ds = str((anomaly_input or {}).get("dataset_id", entities["dataset_id"]))
                a_sid = (
                    (anomaly_input or {}).get("sensor_id")
                    or (entities["sensors"][0] if entities["sensors"] else None)
                    or (session.discussed_sensors[-1] if session.discussed_sensors else None)
                )
                a_idx = int((anomaly_input or {}).get("test_index", test_index))
                a_obs = (anomaly_input or {}).get("observations")
                a_fvec = (anomaly_input or {}).get("feature_vector")
                try:
                    tools_selected.append("anomaly_detection_and_shap")
                    anomaly_output = _run_anomaly_detection_and_explanation(
                        dataset_id=a_ds,
                        sensor_id=a_sid,
                        test_index=a_idx,
                        anomaly_observations=a_obs,
                        feature_vector=a_fvec,
                    )
                    if anomaly_output.get("event"):
                        session.last_anomaly_event = anomaly_output["event"]
                        session.record_sensor(anomaly_output["event"].get("sensor_id"))
                    if anomaly_output.get("explanation"):
                        session.last_explanation = anomaly_output["explanation"]
                except Exception as exc:
                    anomaly_output = {"event": None, "explanation": None, "error": str(exc)}
            else:
                scen = dict(risk_input) if risk_input is not None else (dict(session.last_risk_scenario_input) if session.last_risk_scenario_input else None)
                if scen is not None:
                    session.last_risk_scenario_input = scen
                    if sub_focus == "risk_report":
                        tools_selected.append("generate_risk_report")
                        rep_args: Dict[str, Any] = {"scenario": scen, "guideline_query": "road safety speeding alcohol"}
                        city_ref = location_name or (entities["cities"][0] if entities["cities"] else None)
                        if city_ref:
                            rep_args["city_reference"] = city_ref
                        res_rk = execute_validated_tool("generate_risk_report", rep_args)
                        tool_outputs.append(res_rk)
                        if res_rk["status"] == "OK":
                            session.last_risk_report = res_rk["data"]
                            session.last_risk_prediction = res_rk["data"].get("risk_prediction")
                            session.last_explanation = res_rk["data"].get("shap_explanation")
                    else:
                        tools_selected.append("get_risk_explanation")
                        res_ex = execute_validated_tool("get_risk_explanation", scen)
                        tool_outputs.append(res_ex)
                        if res_ex["status"] == "OK":
                            session.last_risk_prediction = res_ex["data"].get("prediction")
                            session.last_explanation = res_ex["data"].get("explanation")
                else:
                    # Fall back honestly if user mentions a city/sensor without scenario features
                    if entities["sensors"] or session.discussed_sensors:
                        sid = entities["sensors"][0] if entities["sensors"] else session.discussed_sensors[-1]
                        tools_selected.append("get_road_details")
                        tool_outputs.append(execute_validated_tool("get_road_details", {"sensor_id": sid}))
                    missing_notes.append(
                        "Scenario risk scoring requires all 12 standardized road/driver/environment features (`Weather`, `Road_Type`, `Time_of_Day`, `Traffic_Density`, `Speed_Limit`, `Number_of_Vehicles`, `Driver_Alcohol`, `Road_Condition`, `Vehicle_Type`, `Driver_Age`, `Driver_Experience`, `Road_Light_Condition`). Also note 0/532 highway sensors have road-level risk maps."
                    )

        elif intent == "historical_analysis":
            if "weather" in user_query.lower():
                tools_selected.append("get_weather_conditions")
                tool_outputs.append(execute_validated_tool("get_weather_conditions", {"location": location_name or (entities["cities"][0] if entities["cities"] else "India")}))
            elif entities["sensors"] or "sensor" in user_query.lower() or "road details" in user_query.lower():
                sid = entities["sensors"][0] if entities["sensors"] else (session.discussed_sensors[-1] if session.discussed_sensors else "unknown")
                tools_selected.append("get_road_details")
                tool_outputs.append(execute_validated_tool("get_road_details", {"sensor_id": sid}))
            else:
                target_loc = location_name or (entities["cities"][0] if entities["cities"] else None)
                scope = "state" if "state" in user_query.lower() else "city"
                h_args: Dict[str, Any] = {"scope": scope, "top_n": 5}
                if target_loc:
                    h_args["location_name"] = target_loc
                tools_selected.append("get_historical_accidents")
                res_h = execute_validated_tool("get_historical_accidents", h_args)
                tool_outputs.append(res_h)
                if res_h["status"] == "OK":
                    session.last_historical_accidents = res_h["data"]

        elif scenario_input is not None or intent == "scenario_comparison":
            if scenario_input is not None:
                tools_selected.append("scenario_engine")
                try:
                    sc_def = ScenarioDefinition(
                        scenario_type=str(scenario_input["scenario_type"]),
                        domain=str(scenario_input["domain"]),
                        model_id=scenario_input.get("model_id"),
                        parameters=dict(scenario_input.get("parameters") or {}),
                        label=scenario_input.get("label"),
                    )
                    base_in = scenario_input.get("baseline_input")
                    if not isinstance(base_in, Mapping):
                        raise ScenarioValidationError("scenario_input requires mapping field 'baseline_input'.")
                    scenario_sim_obj = run_scenario_simulation(
                        base_in,
                        sc_def,
                        include_explanation=bool(scenario_input.get("include_explanation", True)),
                        include_knowledge=bool(scenario_input.get("include_knowledge", True)),
                        knowledge_top_k=int(scenario_input.get("knowledge_top_k", 3)),
                    )
                    scenario_res_dict = scenario_sim_obj.to_dict()
                    session.last_comparison = scenario_res_dict
                except (KeyError, ScenarioUnsupportedError, ScenarioValidationError, Exception) as exc:
                    missing_notes.append(f"Scenario simulation rejected/unavailable: {exc}")
            else:
                comp_ids = list(identifiers) if identifiers else (entities["sensors"] if len(entities["sensors"]) >= 2 else entities["cities"])
                if len(comp_ids) < 2 and len(session.discussed_sensors) >= 2:
                    comp_ids = session.discussed_sensors[-2:]
                if len(comp_ids) < 2 and len(session.discussed_cities) >= 2:
                    comp_ids = session.discussed_cities[-2:]

                if len(comp_ids) >= 2:
                    domain = "indian_cities" if all(c in _known_cities() for c in comp_ids) else "traffic_sensors"
                    tools_selected.append("compare_road_segments")
                    res_c = execute_validated_tool(
                        "compare_road_segments",
                        {"identifiers": comp_ids[:5], "comparison_domain": domain},
                    )
                    tool_outputs.append(res_c)
                    if res_c["status"] == "OK":
                        session.last_comparison = res_c["data"]
                else:
                    tools_selected.append("compare_road_segments")
                    tool_outputs.append({
                        "tool_name": "compare_road_segments",
                        "status": "UNAVAILABLE",
                        "reason": "Need at least 2 verified sensor IDs (e.g. '773869', '767541'), 2 MoRTH Indian cities, or structured counterfactual scenario_input (0/532 geocoded).",
                    })

        else:
            # safety_guidance | general_road_safety -> retrieve grounded RAG passages + raw chunks
            top_k = 4 if intent == "safety_guidance" else 3
            tools_selected.append("search_safety_guidelines")
            try:
                rag_bundle, rag_cits, rag_embedding_svc = retrieve_guidelines_with_chunks(user_query, top_k=top_k)
                backing_chunks.extend(rag_bundle.selected_chunks)
                tool_outputs.append({
                    "tool_name": "search_safety_guidelines",
                    "status": "OK",
                    "data": {
                        "query": user_query,
                        "total_hits": len(rag_bundle.selected_chunks),
                        "context_text": rag_bundle.formatted_context,
                        "citations": [c.to_dict() for c in rag_cits],
                    },
                    "warnings": [],
                })
            except Exception as exc:
                tool_outputs.append({"tool_name": "search_safety_guidelines", "status": "ERROR", "error": f"Knowledge retrieval failed: {exc}", "reason": str(exc)})

        # 3. Aggregate context strictly separated into compartments (B29)
        session_hist = session.build_relevant_history_summary() if (intent_res.is_follow_up or session.turns) else None
        agg_bundle = build_aggregated_context(
            intent=intent,
            tool_outputs=tool_outputs,
            anomaly_result=anomaly_output,
            scenario_result=scenario_res_dict,
            session_history=session_hist,
            missing_inputs_notes=missing_notes,
            is_hypothetical_scenario=is_hypothetical,
        )

        # 4. Build LLM prompt & invoke provider (B30-B31)
        prompt_task = {
            "traffic_prediction": "traffic_forecasting",
            "road_risk_explanation": "anomaly_interpretation" if sub_focus == "anomaly_explanation" else "accident_risk_interpretation",
            "historical_analysis": "general_road_safety",
            "safety_guidance": "knowledge_grounded",
            "scenario_comparison": "general_road_safety",
            "general_road_safety": "general_road_safety",
        }[intent]

        cit_objs = []
        if agg_bundle.citations:
            from backend.app.rag.citations import Citation
            cit_objs = [Citation(**c) for c in agg_bundle.citations]
        citations_text = format_citations_block(cit_objs) if cit_objs else None

        full_user_msg = build_prompt_messages(
            user_query,
            task_type=prompt_task,
            retrieved_context=agg_bundle.to_structured_prompt_text(),
            citations_block=citations_text,
            structured_json_output=expect_json,
        )

        try:
            llm_resp = self.provider.generate(
                [ChatMessage(role="user", content=full_user_msg)],
                system_instruction=ROADGUARD_SYSTEM_PROMPT,
                response_mime_type="application/json" if expect_json else None,
            )
        except LLMProviderError as exc:
            return OrchestrationResult(
                status="PROVIDER_ERROR",
                session_id=session.session_id,
                query=user_query,
                intent_result=intent_res,
                tools_selected=tools_selected,
                tool_outputs=tool_outputs,
                anomaly_output=anomaly_output,
                aggregated_context=agg_bundle,
                answer_text="",
                citations=agg_bundle.citations,
                response_validation=None,
                citation_validation=None,
                model_name=self.provider.config.model_name,
                provider=self.provider.config.provider,
                error=str(exc),
            )

        # 5. Response & Citation validation (B24 + B20)
        avail_nums = [int(c["citation_number"]) for c in agg_bundle.citations] if agg_bundle.citations else None
        resp_val = validate_llm_response(
            llm_resp.text,
            expect_json=expect_json,
            available_citation_numbers=avail_nums,
            require_citations_when_available=bool(agg_bundle.citations),
            tool_outputs=tool_outputs,
        )

        # Verify citation metadata & Tier-2 support against real retrieved chunks when available
        cit_val: Optional[CitationValidationResult] = None
        if cit_objs:
            if backing_chunks:
                cit_val = validate_citations(
                    cit_objs,
                    backing_chunks,
                    answer_text=llm_resp.text,
                    embedding_service=rag_embedding_svc,
                )
            else:
                from backend.app.rag.retrieval import RetrievedChunk
                fallback_chunks = [
                    RetrievedChunk(
                        rank=c.citation_number,
                        chunk_id=c.chunk_id,
                        chunk_key=c.chunk_key,
                        doc_id=c.doc_id,
                        score=1.0,
                        dense_score=1.0,
                        lexical_score=None,
                        retrieval_mode="hybrid_rrf",
                        page=c.page or 1,
                        section=c.section,
                        title=c.title,
                        category=c.category or "",
                        source=c.source,
                        document_identifier=c.document_identifier or "",
                        text=c.quoted_excerpt,
                        metadata={"total_pages": max(1, c.page or 1)},
                    )
                    for c in cit_objs
                ]
                cit_val = validate_citations(cit_objs, fallback_chunks, answer_text=llm_resp.text)

        cit_meta_ok = True if cit_val is None else bool(cit_val.metadata_all_valid)
        status = "OK" if (resp_val.valid and cit_meta_ok) else "VALIDATION_FAILED"

        gen_report_dict: Optional[Dict[str, Any]] = None
        rep_val_res: Optional[ReportValidationResult] = None
        if generate_report and status == "OK":
            rep_obj = None
            if scenario_sim_obj is not None:
                rep_obj = generate_scenario_comparison_report(scenario_sim_obj)
            elif anomaly_output and anomaly_output.get("event"):
                rep_obj = generate_anomaly_report(
                    anomaly_output["event"],
                    explanation=anomaly_output.get("explanation"),
                    supporting_knowledge=agg_bundle.retrieved_context_text or None,
                    citations=cit_objs,
                )
            elif intent == "traffic_prediction" and tool_outputs and tool_outputs[-1].get("status") == "OK":
                rep_obj = generate_traffic_forecast_report(
                    tool_outputs[-1]["data"],
                    supporting_knowledge=agg_bundle.retrieved_context_text or None,
                    citations=cit_objs,
                )
            elif intent == "road_risk_explanation" and tool_outputs and tool_outputs[0].get("status") == "OK":
                td = tool_outputs[0]["data"]
                pred_p = td.get("prediction") or td.get("risk_prediction") or {}
                exp_p = td.get("explanation") or td.get("shap_explanation")
                if pred_p:
                    rep_obj = generate_accident_risk_report(
                        pred_p,
                        explanation=exp_p,
                        supporting_knowledge=agg_bundle.retrieved_context_text or None,
                        citations=cit_objs,
                    )
            elif agg_bundle.retrieved_context_text and cit_objs:
                rep_obj = generate_general_knowledge_report(
                    user_query,
                    synthesized_answer=llm_resp.text,
                    supporting_knowledge=agg_bundle.retrieved_context_text,
                    citations=cit_objs,
                    llm_model_name=llm_resp.model_name,
                )
            if rep_obj is not None:
                rep_val_res = validate_generated_report(rep_obj, backing_chunks=backing_chunks or None)
                gen_report_dict = rep_obj.to_dict()
                session.last_risk_report = gen_report_dict

        if status == "OK":
            session.append_turn(
                user_query=user_query,
                intent=intent,
                sub_focus=sub_focus,
                answer_text=llm_resp.text,
                tools_invoked=tools_selected,
                citations=agg_bundle.citations,
            )

        err_parts = [i.message for i in resp_val.issues if i.severity == "ERROR"]
        if cit_val is not None and not cit_val.metadata_all_valid:
            err_parts.extend(i.message for i in cit_val.issues if i.severity == "ERROR")

        return OrchestrationResult(
            status=status,
            session_id=session.session_id,
            query=user_query,
            intent_result=intent_res,
            tools_selected=tools_selected,
            tool_outputs=tool_outputs,
            anomaly_output=anomaly_output,
            scenario_result=scenario_res_dict,
            generated_report=gen_report_dict,
            report_validation=rep_val_res,
            aggregated_context=agg_bundle,
            answer_text=llm_resp.text,
            citations=agg_bundle.citations,
            response_validation=resp_val,
            citation_validation=cit_val,
            model_name=llm_resp.model_name,
            provider=llm_resp.provider,
            error=None if status == "OK" else "; ".join(err_parts),
        )
