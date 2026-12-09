"""Shared Route Utilities for Envelope Formatting & Controlled Error/Audit Logging (C16–C29)."""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional, TypeVar

from fastapi import Request, status
from sqlalchemy.exc import SQLAlchemyError

from backend.app.core.exceptions import RoadguardAPIError, ServiceUnavailableError
from backend.app.core.logging import log_structured_event
from backend.app.schemas.common import APIResponse, ResponseMeta
from backend.app.services._storage_utils import StorageValidationError

T = TypeVar("T")


def ok_envelope(
    request: Request,
    data: T,
    *,
    status_label: str = "OK",
    message: Optional[str] = None,
) -> APIResponse[T]:
    """Build standardized ROADGUARD v1 success envelope."""
    req_id = getattr(request.state, "request_id", None)
    return APIResponse[T](
        success=True,
        status=status_label,
        data=data,
        message=message,
        meta=ResponseMeta.now(request_id=req_id, api_version="v1"),
    )


def raise_for_tool_failure(component: str, result: Mapping[str, Any]) -> None:
    """Translate structured tool UNAVAILABLE / ERROR dicts into predictable HTTP errors and log safely."""
    res_status = str(result.get("status") or "").upper()
    reason = str(result.get("reason") or result.get("error") or "Upstream service failure.")
    low = reason.lower()

    log_structured_event(
        "services.tool",
        event="AI_TOOL_FAILURE",
        level=logging.WARNING if res_status == "UNAVAILABLE" else logging.ERROR,
        outcome=res_status or "ERROR",
        reason=reason,
        details={"component": component},
    )

    if res_status == "UNAVAILABLE":
        raise ServiceUnavailableError(component, reason)
    if "unknown sensor_id" in low or "missing" in low or "not found" in low:
        if "unknown sensor_id" in low or "does not exist" in low:
            raise RoadguardAPIError(
                code="NOT_FOUND",
                message=reason,
                status_code=status.HTTP_404_NOT_FOUND,
            )
    if "out of bounds" in low or "invalid" in low or "validation" in low or "unknown" in low:
        raise RoadguardAPIError(
            code="INVALID_INPUT",
            message=reason,
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )
    raise RoadguardAPIError(
        code="EXECUTION_ERROR",
        message=reason,
        status_code=status.HTTP_400_BAD_REQUEST,
    )


def handle_storage_exception(exc: Exception) -> None:
    """Convert storage validation or DB availability errors cleanly with safe structured logging."""
    if isinstance(exc, StorageValidationError):
        msg = str(exc)
        log_structured_event(
            "services.storage",
            event="STORAGE_VALIDATION_FAILED",
            level=logging.WARNING,
            outcome="REJECTED",
            reason=msg,
        )
        code_status = (
            status.HTTP_404_NOT_FOUND
            if "does not exist" in msg.lower()
            else status.HTTP_422_UNPROCESSABLE_CONTENT
        )
        raise RoadguardAPIError(
            code="STORAGE_VALIDATION_ERROR",
            message=msg,
            status_code=code_status,
        ) from exc
    if isinstance(exc, SQLAlchemyError):
        log_structured_event(
            "services.database",
            event="DATABASE_OPERATION_FAILED",
            level=logging.ERROR,
            outcome="UNAVAILABLE",
            reason=type(exc).__name__,
        )
        raise ServiceUnavailableError("database", "Database query failed or schema is not initialized.") from exc
    raise exc
