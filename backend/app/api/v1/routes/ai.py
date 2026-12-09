"""Knowledge Search (C22) & AI Chat Orchestration (C23) API Endpoints."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.app.api.v1.deps import get_orchestrator, get_request_db, require_api_key
from backend.app.core.exceptions import RoadguardAPIError, ServiceUnavailableError
from backend.app.core.logging import get_logger
from backend.app.intelligence.orchestrator import RoadguardOrchestrator
from backend.app.llm.tools.registry import retrieve_guidelines_with_chunks
from backend.app.services.ai_audit import record_ai_turn_audit
from backend.app.schemas.ai import (
    AIChatData,
    AIChatRequest,
    KnowledgeChunkHit,
    KnowledgeSearchData,
    KnowledgeSearchRequest,
)
from backend.app.schemas.common import APIResponse

from ._helpers import ok_envelope

router = APIRouter(
    tags=["Knowledge Search & AI Orchestration (C22–C23)"],
    dependencies=[Depends(require_api_key)],
)


@router.post(
    "/knowledge/search",
    response_model=APIResponse[KnowledgeSearchData],
    summary="C22: Hybrid Knowledge Base Retrieval with Citations",
)
def search_knowledge_base(
    payload: KnowledgeSearchRequest,
    request: Request,
) -> APIResponse[KnowledgeSearchData]:
    """Query Group B Hybrid RRF RAG index (Qdrant + BM25) with traceable citations."""
    clean_query = payload.query.strip()
    if len(clean_query) < 2:
        raise RoadguardAPIError(
            code="VALIDATION_ERROR",
            message="Search query must contain at least 2 non-whitespace characters.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )

    resolved_category = payload.normalized_category()
    try:
        bundle, cits, _ = retrieve_guidelines_with_chunks(
            clean_query,
            top_k=payload.top_k,
            category=resolved_category,
        )
    except Exception as exc:
        raise ServiceUnavailableError("knowledge_base", f"Knowledge retrieval unavailable: {exc}") from exc

    hits: List[KnowledgeChunkHit] = []
    for ch in bundle.selected_chunks:
        text_val = getattr(ch, "text", "") or ""
        hits.append(
            KnowledgeChunkHit(
                chunk_id=str(getattr(ch, "chunk_id", "")),
                title=str(getattr(ch, "title", "")),
                source=str(getattr(ch, "source", "")),
                category=str(getattr(ch, "category", "")),
                page=getattr(ch, "page", None),
                section=getattr(ch, "section", None),
                excerpt=text_val[:400] + ("..." if len(text_val) > 400 else ""),
                score=float(ch.score) if getattr(ch, "score", None) is not None else None,
            )
        )

    data = KnowledgeSearchData(
        query=clean_query,
        category_filter=resolved_category,
        total_hits=len(hits),
        context_text=bundle.formatted_context,
        hits=hits,
        citations=[c.to_dict() for c in cits],
    )
    return ok_envelope(
        request,
        data,
        message=f"Retrieved {len(hits)} grounded knowledge passage(s).",
    )


@router.post(
    "/ai/chat",
    response_model=APIResponse[AIChatData],
    summary="C23: Grounded ROADGUARD AI Chat & Orchestration",
)
def ai_chat(
    payload: AIChatRequest,
    request: Request,
    orchestrator: RoadguardOrchestrator = Depends(get_orchestrator),
    db: Session = Depends(get_request_db),
) -> APIResponse[AIChatData]:
    """Invoke Group B B28–B32 multi-turn orchestrator with intent routing, tools, RAG & citations."""
    msg = payload.message.strip()
    if not msg:
        raise RoadguardAPIError(
            code="VALIDATION_ERROR",
            message="Chat message cannot be empty or whitespace.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )

    result = orchestrator.handle_query(
        msg,
        session_id=payload.session_id,
        traffic_input=payload.traffic_input,
        risk_input=payload.risk_input,
        anomaly_input=payload.anomaly_input,
        scenario_input=payload.scenario_input,
        identifiers=payload.identifiers,
        location_name=payload.location_name,
        test_index=payload.test_index,
        expect_json=payload.expect_json,
        generate_report=payload.generate_report,
    )

    if result.status == "PROVIDER_ERROR":
        raise ServiceUnavailableError(
            "llm_provider",
            result.error or "Configured LLM provider failed or credentials are missing.",
        )
    if result.status != "OK":
        raise RoadguardAPIError(
            code="AI_RESPONSE_VALIDATION_FAILED",
            message=result.error or "AI response failed grounding or citation validation.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )

    session = orchestrator.session_store.get_or_create(result.session_id)
    principal = getattr(request.state, "principal", None)
    try:
        record_ai_turn_audit(
            db,
            result,
            user_id=getattr(principal, "user_id", None),
            discussed_sensors=session.discussed_sensors,
            discussed_cities=session.discussed_cities,
        )
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        get_logger("services.ai_audit").warning("AI turn audit persistence skipped (%s).", type(exc).__name__)
    data = AIChatData(
        orchestration_status=result.status,
        session_id=result.session_id,
        query=result.query,
        intent=result.intent_result.intent,
        intent_confidence=float(result.intent_result.confidence),
        is_follow_up=bool(result.intent_result.is_follow_up),
        tools_selected=list(result.tools_selected),
        tool_outputs=list(result.tool_outputs),
        anomaly_output=result.anomaly_output,
        scenario_result=result.scenario_result,
        generated_report=result.generated_report,
        report_validation=result.report_validation.to_dict() if result.report_validation else None,
        answer_text=result.answer_text,
        citations=list(result.citations),
        response_validation=result.response_validation.to_dict() if result.response_validation else None,
        citation_validation=result.citation_validation.to_dict() if result.citation_validation else None,
        session_turns_count=len(session.turns),
        discussed_sensors=list(session.discussed_sensors),
        discussed_cities=list(session.discussed_cities),
        model_name=result.model_name,
        provider=result.provider,
        error=result.error,
    )
    return ok_envelope(
        request,
        data,
        message=f"Generated grounded AI response (intent={data.intent}, session_id={data.session_id}).",
    )
