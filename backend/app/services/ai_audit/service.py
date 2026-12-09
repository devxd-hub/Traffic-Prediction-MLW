"""AI Conversation, Message & Tool Execution DB Audit Service (C43)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.intelligence.orchestrator.pipeline import OrchestrationResult
from backend.app.models.auth_and_ai import AIConversation, AIMessage, ToolLog


def record_ai_turn_audit(
    db: Session,
    result: OrchestrationResult,
    *,
    user_id: Optional[str] = None,
    discussed_sensors: Optional[List[str]] = None,
    discussed_cities: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Persist AIConversation, user+assistant AIMessage turns, and ToolLog records."""
    conv = db.get(AIConversation, result.session_id)
    if conv is None:
        conv = AIConversation(
            conversation_id=result.session_id,
            user_id=user_id,
            title=result.query[:120],
            last_intent=result.intent_result.intent,
            discussed_sensors_json=list(discussed_sensors or ()),
            discussed_cities_json=list(discussed_cities or ()),
        )
        db.add(conv)
        db.flush()
    else:
        if user_id and not conv.user_id:
            conv.user_id = user_id
        conv.last_intent = result.intent_result.intent
        if discussed_sensors is not None:
            conv.discussed_sensors_json = list(discussed_sensors)
        if discussed_cities is not None:
            conv.discussed_cities_json = list(discussed_cities)

    user_msg = AIMessage(
        conversation_id=result.session_id,
        role="user",
        content=result.query,
        intent=result.intent_result.intent,
    )
    db.add(user_msg)

    val_status = None
    if result.response_validation is not None:
        val_status = "VALID" if result.response_validation.valid else "FAILED"

    asst_msg = AIMessage(
        conversation_id=result.session_id,
        role="assistant",
        content=result.answer_text or f"[{result.status}] {result.error or ''}",
        intent=result.intent_result.intent,
        llm_model_name=result.model_name,
        validation_status=val_status or result.status,
        citations_json=list(result.citations),
    )
    db.add(asst_msg)
    db.flush()

    tool_log_ids: List[int] = []
    for idx, t_out in enumerate(result.tool_outputs):
        tool_name = str(
            t_out.get("tool_name")
            or (result.tools_selected[idx] if idx < len(result.tools_selected) else "unknown_tool")
        )
        t_status = str(t_out.get("status") or "OK")
        t_err = t_out.get("error") or t_out.get("reason")
        tl = ToolLog(
            conversation_id=result.session_id,
            message_id=asst_msg.message_id,
            tool_name=tool_name,
            arguments_json={"session_intent": result.intent_result.intent, "query": result.query[:200]},
            execution_status=t_status,
            error_message=str(t_err) if t_err else None,
        )
        db.add(tl)
        db.flush()
        tool_log_ids.append(tl.log_id)

    return {
        "conversation_id": conv.conversation_id,
        "assistant_message_id": asst_msg.message_id,
        "tool_log_ids": tool_log_ids,
    }


def query_conversation_audit(db: Session, conversation_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve persisted conversation turns & tool logs for integration inspection."""
    conv = db.get(AIConversation, conversation_id)
    if conv is None:
        return None
    msgs = db.scalars(
        select(AIMessage)
        .where(AIMessage.conversation_id == conversation_id)
        .order_by(AIMessage.message_id.asc())
    ).all()
    logs = db.scalars(
        select(ToolLog)
        .where(ToolLog.conversation_id == conversation_id)
        .order_by(ToolLog.log_id.asc())
    ).all()
    return {
        "conversation_id": conv.conversation_id,
        "user_id": conv.user_id,
        "last_intent": conv.last_intent,
        "discussed_sensors": conv.discussed_sensors_json or [],
        "discussed_cities": conv.discussed_cities_json or [],
        "messages": [
            {
                "message_id": m.message_id,
                "role": m.role,
                "intent": m.intent,
                "llm_model_name": m.llm_model_name,
                "validation_status": m.validation_status,
                "citations_count": len(m.citations_json or ()),
            }
            for m in msgs
        ],
        "tool_logs": [
            {
                "log_id": t.log_id,
                "tool_name": t.tool_name,
                "execution_status": t.execution_status,
                "error_message": t.error_message,
            }
            for t in logs
        ],
    }
