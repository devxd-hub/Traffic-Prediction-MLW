"""Predictable API Exceptions & Global Safe Logging Error Handlers (C4, C29)."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app.core.logging import get_logger, log_structured_event, sanitize_sensitive_text
from backend.app.schemas.common import ErrorDetail, ErrorResponse, ResponseMeta

logger = get_logger("exceptions")


class RoadguardAPIError(Exception):
    """Base structured HTTP error for predictable JSON API failure envelopes."""

    def __init__(
        self,
        *,
        code: str,
        message: str,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        details: Optional[List[Dict[str, Any]]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = int(status_code)
        self.details = list(details or [])
        self.headers = dict(headers) if headers else None


class InvalidIdentifierError(RoadguardAPIError):
    """Raised when a path or body identifier fails strict format validation."""

    def __init__(self, identifier_name: str, reason: str) -> None:
        super().__init__(
            code="INVALID_IDENTIFIER",
            message=f"Invalid identifier '{identifier_name}': {reason}",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )


class ServiceUnavailableError(RoadguardAPIError):
    """Raised when a downstream dependency or artifact bundle is unavailable."""

    def __init__(self, component: str, reason: str) -> None:
        super().__init__(
            code="SERVICE_UNAVAILABLE",
            message=f"Component '{component}' is unavailable: {reason}",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )


def _extract_request_id(request: Request) -> Optional[str]:
    return getattr(request.state, "request_id", None)


def register_exception_handlers(app: FastAPI) -> None:
    """Attach consistent JSON error handlers that scrub sensitive values and suppress stack traces."""

    @app.exception_handler(RoadguardAPIError)
    async def _roadguard_error_handler(request: Request, exc: RoadguardAPIError) -> JSONResponse:
        req_id = _extract_request_id(request)
        log_structured_event(
            "api.error",
            event=f"API_{exc.code}",
            level=logging.WARNING if exc.status_code < 500 else logging.ERROR,
            request_id=req_id,
            path=str(request.url.path),
            status_code=exc.status_code,
            outcome="ERROR",
            reason=exc.message,
        )
        safe_msg = sanitize_sensitive_text(exc.message)
        body = ErrorResponse(
            error=ErrorDetail(
                code=exc.code,
                message=safe_msg,
                status_code=exc.status_code,
                details=exc.details,
            ),
            meta=ResponseMeta.now(request_id=req_id),
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=body.model_dump(mode="json"),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        req_id = _extract_request_id(request)
        details = [
            {
                "loc": ".".join(str(part) for part in err.get("loc", ())),
                "msg": sanitize_sensitive_text(str(err.get("msg", "Invalid value"))),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        code_status = status.HTTP_422_UNPROCESSABLE_CONTENT
        log_structured_event(
            "api.validation",
            event="REQUEST_VALIDATION_FAILED",
            level=logging.WARNING,
            request_id=req_id,
            path=str(request.url.path),
            status_code=code_status,
            outcome="REJECTED",
            details={"error_count": len(details)},
        )
        body = ErrorResponse(
            error=ErrorDetail(
                code="VALIDATION_ERROR",
                message="Request validation failed. Inspect 'details' for field-level errors.",
                status_code=code_status,
                details=details,
            ),
            meta=ResponseMeta.now(request_id=req_id),
        )
        return JSONResponse(status_code=code_status, content=body.model_dump(mode="json"))

    @app.exception_handler(StarletteHTTPException)
    async def _http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        req_id = _extract_request_id(request)
        safe_detail = sanitize_sensitive_text(str(exc.detail))
        log_structured_event(
            "api.http",
            event=f"HTTP_{exc.status_code}",
            level=logging.WARNING if exc.status_code < 500 else logging.ERROR,
            request_id=req_id,
            path=str(request.url.path),
            status_code=int(exc.status_code),
            outcome="ERROR",
            reason=safe_detail,
        )
        body = ErrorResponse(
            error=ErrorDetail(
                code=f"HTTP_{exc.status_code}",
                message=safe_detail,
                status_code=int(exc.status_code),
            ),
            meta=ResponseMeta.now(request_id=req_id),
        )
        return JSONResponse(status_code=exc.status_code, content=body.model_dump(mode="json"))

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        req_id = _extract_request_id(request)
        code_status = status.HTTP_500_INTERNAL_SERVER_ERROR
        # Record sanitized internal failure safely without returning stack traces to clients
        logger.error(
            "UNHANDLED_EXCEPTION request_id=%s path=%s exc_type=%s",
            req_id,
            request.url.path,
            type(exc).__name__,
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        body = ErrorResponse(
            error=ErrorDetail(
                code="INTERNAL_SERVER_ERROR",
                message="Unexpected internal server error occurred.",
                status_code=code_status,
            ),
            meta=ResponseMeta.now(request_id=req_id),
        )
        return JSONResponse(status_code=code_status, content=body.model_dump(mode="json"))
