"""Scenario Simulation (C24) & Report Generation/Validation (C25) API Endpoints."""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter, Depends, Query, Request, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.app.api.v1.deps import get_request_db, require_api_key
from backend.app.core.exceptions import RoadguardAPIError, ServiceUnavailableError
from backend.app.intelligence.orchestrator.pipeline import _run_anomaly_detection_and_explanation
from backend.app.intelligence.report_generator import (
    generate_accident_risk_report,
    generate_anomaly_report,
    generate_general_knowledge_report,
    generate_scenario_comparison_report,
    generate_traffic_forecast_report,
    validate_generated_report,
)
from backend.app.intelligence.scenario_engine import (
    ScenarioDefinition,
    ScenarioUnsupportedError,
    ScenarioValidationError,
    run_scenario_simulation,
)
from backend.app.llm.tools import execute_validated_tool
from backend.app.llm.tools.registry import retrieve_guidelines_with_chunks
from backend.app.ml.accident_risk.inference import RiskValidationError
from backend.app.ml.traffic.inference import ForecastInferenceError
from backend.app.schemas.common import APIResponse
from backend.app.schemas.scenario_report import (
    ReportArchiveListData,
    ReportGenerateData,
    ReportGenerateRequest,
    ScenarioSimulateData,
    ScenarioSimulateRequest,
)
from backend.app.services.reports import list_generated_reports, save_generated_report

from ._helpers import ok_envelope, raise_for_tool_failure

router = APIRouter(
    tags=["Scenario Simulation & Reporting (C24–C25)"],
    dependencies=[Depends(require_api_key)],
)


def _execute_scenario(payload: ScenarioSimulateRequest):
    try:
        sc_def = ScenarioDefinition(
            scenario_type=payload.scenario_type,
            domain=payload.domain,
            model_id=payload.model_id,
            parameters=dict(payload.parameters),
            label=payload.label,
        )
        return run_scenario_simulation(
            payload.baseline_input,
            sc_def,
            include_explanation=payload.include_explanation,
            include_knowledge=payload.include_knowledge,
            knowledge_top_k=payload.knowledge_top_k,
        )
    except (ScenarioUnsupportedError, ScenarioValidationError, RiskValidationError) as exc:
        raise RoadguardAPIError(
            code="INVALID_SCENARIO",
            message=str(exc),
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        ) from exc
    except ForecastInferenceError as exc:
        raise RoadguardAPIError(
            code="FORECAST_SCENARIO_ERROR",
            message=str(exc),
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        ) from exc
    except FileNotFoundError as exc:
        raise ServiceUnavailableError("scenario_models", str(exc)) from exc


@router.post(
    "/scenarios/simulate",
    response_model=APIResponse[ScenarioSimulateData],
    summary="C24: Counterfactual What-If Scenario Simulation & Comparison",
)
def simulate_scenario(
    payload: ScenarioSimulateRequest,
    request: Request,
) -> APIResponse[ScenarioSimulateData]:
    """Run Group B B33–B37 counterfactual simulation explicitly marked hypothetical."""
    sim_res = _execute_scenario(payload)
    out = ScenarioSimulateData(is_hypothetical=True, **sim_res.to_dict())
    return ok_envelope(
        request,
        out,
        message=f"Completed hypothetical '{payload.scenario_type}' scenario comparison on '{payload.domain}'.",
    )


@router.post(
    "/reports/generate",
    response_model=APIResponse[ReportGenerateData],
    summary="C25: Structured AI Report Generation & Traceability Validation",
)
def generate_validated_report(
    payload: ReportGenerateRequest,
    request: Request,
    db: Session = Depends(get_request_db),
) -> APIResponse[ReportGenerateData]:
    """Generate and validate structured multi-domain ROADGUARD reports (JSON + Markdown)."""
    backing_chunks: List[Any] = []
    kb_text = payload.supporting_knowledge
    citations: List[Any] = list(payload.citations)

    if payload.report_type == "traffic_forecasting":
        pred_dict = dict(payload.prediction or {})
        if not pred_dict:
            tool_res = execute_validated_tool("get_traffic_forecast", dict(payload.forecast_request or {}))
            if tool_res.get("status") != "OK":
                raise_for_tool_failure("traffic_forecast", tool_res)
            pred_dict = dict(tool_res["data"])
        rep_obj = generate_traffic_forecast_report(
            pred_dict,
            explanation=payload.explanation,
            sensor_metadata=payload.sensor_metadata,
            supporting_knowledge=kb_text,
            citations=citations,
        )

    elif payload.report_type == "accident_risk":
        pred_dict = dict(payload.prediction or {})
        exp_dict = payload.explanation
        if not pred_dict:
            tool_name = "get_risk_explanation" if exp_dict is None else "get_accident_risk"
            tool_res = execute_validated_tool(tool_name, dict(payload.risk_request or {}))
            if tool_res.get("status") != "OK":
                raise_for_tool_failure("accident_risk", tool_res)
            if tool_name == "get_risk_explanation":
                pred_dict = dict(tool_res["data"]["prediction"])
                exp_dict = tool_res["data"].get("explanation")
            else:
                pred_dict = dict(tool_res["data"])
        rep_obj = generate_accident_risk_report(
            pred_dict,
            explanation=exp_dict,
            historical_city_context=payload.historical_city_context,
            supporting_knowledge=kb_text,
            citations=citations,
        )

    elif payload.report_type == "anomaly_detection":
        ev_dict = dict(payload.anomaly_event or {})
        exp_dict = payload.explanation
        if not ev_dict:
            try:
                anom_res = _run_anomaly_detection_and_explanation(**dict(payload.anomaly_request or {}))
            except (KeyError, ValueError) as exc:
                raise RoadguardAPIError(
                    code="INVALID_ANOMALY_REPORT_INPUT",
                    message=str(exc),
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                ) from exc
            except FileNotFoundError as exc:
                raise ServiceUnavailableError("anomaly_model", str(exc)) from exc
            ev_dict = anom_res["event"]
            if exp_dict is None:
                exp_dict = anom_res.get("explanation")
        rep_obj = generate_anomaly_report(
            ev_dict,
            explanation=exp_dict,
            supporting_knowledge=kb_text,
            citations=citations,
        )

    elif payload.report_type == "scenario_comparison":
        assert payload.scenario_request is not None
        sim_res = _execute_scenario(payload.scenario_request)
        rep_obj = generate_scenario_comparison_report(sim_res)

    else:
        assert payload.knowledge_query is not None
        if not kb_text or not citations:
            try:
                bundle, cit_objs, _ = retrieve_guidelines_with_chunks(payload.knowledge_query, top_k=4)
                backing_chunks.extend(bundle.selected_chunks)
                kb_text = kb_text or bundle.formatted_context
                if not citations:
                    citations = [c.to_dict() for c in cit_objs]
            except Exception as exc:
                raise ServiceUnavailableError("knowledge_base", f"Knowledge retrieval unavailable: {exc}") from exc

        answer_summary = (
            payload.synthesized_answer
            or f"Retrieved {len(citations)} grounded knowledge passage(s) addressing '{payload.knowledge_query}'."
        )
        rep_obj = generate_general_knowledge_report(
            payload.knowledge_query,
            synthesized_answer=answer_summary,
            supporting_knowledge=kb_text or "",
            citations=citations,
        )

    val_res = validate_generated_report(rep_obj, backing_chunks=backing_chunks or None)
    if payload.strict_validation and not val_res.valid:
        raise RoadguardAPIError(
            code="REPORT_VALIDATION_FAILED",
            message="Generated report failed strict traceability/schema validation.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            details=[{"severity": i.severity, "code": i.code, "message": i.message} for i in val_res.issues],
        )

    markdown = rep_obj.to_markdown() if payload.include_markdown else None
    archive_id = None
    persisted = False
    if payload.persist:
        try:
            principal = getattr(request.state, "principal", None)
            archived = save_generated_report(
                db,
                report_type=payload.report_type,
                report=rep_obj.to_dict(),
                validation=val_res.to_dict(),
                markdown=markdown,
                created_by_user_id=getattr(principal, "user_id", None),
            )
            db.commit()
            archive_id = archived.archive_id
            persisted = True
        except SQLAlchemyError as exc:
            db.rollback()
            raise ServiceUnavailableError("report_archive", "Generated report could not be persisted.") from exc

    out = ReportGenerateData(
        report=rep_obj.to_dict(),
        markdown=markdown,
        validation=val_res.to_dict(),
        archive_id=archive_id,
        persisted=persisted,
    )
    return ok_envelope(
        request,
        out,
        status_label="OK" if val_res.valid else "VALIDATION_WARNINGS",
        message=f"Generated '{payload.report_type}' report (valid={val_res.valid}).",
    )


@router.get(
    "/reports",
    response_model=APIResponse[ReportArchiveListData],
    summary="List Persisted Generated Reports",
)
def list_persisted_reports(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_request_db),
) -> APIResponse[ReportArchiveListData]:
    """Return server-persisted reports; unauthenticated development lists shared local records."""
    try:
        principal = getattr(request.state, "principal", None)
        rows = list_generated_reports(
            db,
            limit=limit,
            created_by_user_id=getattr(principal, "user_id", None),
        )
    except SQLAlchemyError as exc:
        raise ServiceUnavailableError("report_archive", "Persisted report archive is unavailable.") from exc
    return ok_envelope(
        request,
        ReportArchiveListData(count=len(rows), reports=rows),
        message=f"Retrieved {len(rows)} persisted report(s).",
    )
