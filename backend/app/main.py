"""ROADGUARD FastAPI Application Entry Point, Lifecycle & Security Middleware (C1–C4, C26–C29)."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import time
from typing import AsyncIterator, Dict, Optional
import uuid

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.v1 import api_v1_router
from backend.app.core.config import Settings, get_settings
from backend.app.core.exceptions import register_exception_handlers
from backend.app.core.logging import configure_logging, get_logger, log_structured_event
from backend.app.core.monitoring import OperationalMetrics
from backend.app.core.security import SlidingWindowRateLimiter
from backend.app.database import reset_db_manager
from backend.app.schemas.common import ErrorDetail, ErrorResponse, ResponseMeta
from backend.app.services.system_health import run_startup_validation

logger = get_logger("main")


def _json_middleware_error(
    *,
    code: str,
    message: str,
    status_code: int,
    request_id: str,
    headers: Optional[Dict[str, str]] = None,
) -> JSONResponse:
    body = ErrorResponse(
        error=ErrorDetail(
            code=code,
            message=message,
            status_code=status_code,
        ),
        meta=ResponseMeta.now(request_id=request_id),
    )
    resp_headers = {"X-Request-ID": request_id, "X-API-Version": "v1"}
    if headers:
        resp_headers.update(headers)
    return JSONResponse(status_code=status_code, content=body.model_dump(mode="json"), headers=resp_headers)


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    """Create and configure a clean, security-hardened ROADGUARD FastAPI instance."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    @asynccontextmanager
    async def lifespan(app_inst: FastAPI) -> AsyncIterator[None]:
        app_inst.state.settings = resolved_settings
        startup_res = run_startup_validation(resolved_settings)
        app_inst.state.startup_validated = bool(startup_res["validated"])
        app_inst.state.startup_components = startup_res["components"]
        logger.info(
            "Started %s v%s (%s) at prefix=%s auth_required=%s",
            resolved_settings.app_name,
            resolved_settings.app_version,
            resolved_settings.app_env,
            resolved_settings.api_v1_prefix,
            resolved_settings.auth_required,
        )
        try:
            yield
        finally:
            app_inst.state.startup_validated = False
            reset_db_manager()
            logger.info("Shutting down %s cleanly.", resolved_settings.app_name)

    prefix = resolved_settings.api_v1_prefix
    app_inst = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "ROADGUARD backend API exposing versioned `/api/v1` endpoints for authentication, RBAC admin, "
            "ML traffic intelligence, accident-risk scoring, RAG knowledge grounding, and scenario analysis."
        ),
        openapi_url=f"{prefix}/openapi.json",
        docs_url=f"{prefix}/docs",
        redoc_url=f"{prefix}/redoc",
        lifespan=lifespan,
    )
    app_inst.state.settings = resolved_settings
    app_inst.state.startup_validated = False
    rate_limiter = SlidingWindowRateLimiter(window_seconds=60)
    app_inst.state.rate_limiter = rate_limiter
    metrics = OperationalMetrics()
    app_inst.state.metrics = metrics

    @app_inst.middleware("http")
    async def security_and_context_middleware(request: Request, call_next):
        req_start = time.perf_counter()
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = req_id
        path = request.url.path

        # 1. Request body size limit (Content-Length + chunked guard)
        max_bytes = resolved_settings.max_request_body_bytes
        raw_cl = request.headers.get("content-length")
        if raw_cl is not None:
            try:
                if int(raw_cl) > max_bytes:
                    log_structured_event(
                        "security.http",
                        event="REQUEST_BODY_TOO_LARGE",
                        level=logging.WARNING,
                        request_id=req_id,
                        path=path,
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        outcome="REJECTED",
                        details={"content_length": int(raw_cl), "max_bytes": max_bytes},
                    )
                    return _json_middleware_error(
                        code="CONTENT_TOO_LARGE",
                        message=f"Request payload exceeds maximum allowed size ({max_bytes} bytes).",
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        request_id=req_id,
                    )
            except ValueError:
                return _json_middleware_error(
                    code="INVALID_CONTENT_LENGTH",
                    message="Malformed Content-Length header.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    request_id=req_id,
                )

        if request.method in ("POST", "PUT", "PATCH"):
            body_bytes = await request.body()
            if len(body_bytes) > max_bytes:
                log_structured_event(
                    "security.http",
                    event="REQUEST_BODY_TOO_LARGE",
                    level=logging.WARNING,
                    request_id=req_id,
                    path=path,
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    outcome="REJECTED",
                    details={"actual_bytes": len(body_bytes), "max_bytes": max_bytes},
                )
                return _json_middleware_error(
                    code="CONTENT_TOO_LARGE",
                    message=f"Request payload exceeds maximum allowed size ({max_bytes} bytes).",
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    request_id=req_id,
                )

        # 2. Sliding-window rate limiting (health probe exempt)
        if resolved_settings.rate_limit_enabled and path != f"{prefix}/health":
            client_ip = request.client.host if request.client else "unknown"
            is_auth_route = path in (f"{prefix}/auth/login", f"{prefix}/auth/register")
            bucket = "auth" if is_auth_route else "api"
            limit = (
                resolved_settings.rate_limit_auth_per_minute
                if is_auth_route
                else resolved_settings.rate_limit_requests_per_minute
            )
            allowed, remaining, retry_after = rate_limiter.check(bucket, client_ip, limit=limit)
            if not allowed:
                log_structured_event(
                    "security.ratelimit",
                    event="RATE_LIMIT_EXCEEDED",
                    level=logging.WARNING,
                    request_id=req_id,
                    path=path,
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    outcome="THROTTLED",
                    details={"bucket": bucket, "limit_per_min": limit},
                )
                return _json_middleware_error(
                    code="RATE_LIMIT_EXCEEDED",
                    message="Rate limit exceeded. Retry after cooldown.",
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    request_id=req_id,
                    headers={"Retry-After": str(retry_after)},
                )
            rate_limit_rem = str(remaining)
        else:
            rate_limit_rem = None

        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - req_start) * 1000.0
        metrics.record(
            method=request.method,
            path=path,
            status_code=response.status_code,
            duration_ms=elapsed_ms,
        )
        response.headers["X-Request-ID"] = req_id
        response.headers["X-API-Version"] = "v1"
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if path.startswith(f"{prefix}/auth/") or path.startswith(f"{prefix}/admin/"):
            response.headers["Cache-Control"] = "no-store"
        if rate_limit_rem is not None:
            response.headers["X-RateLimit-Remaining"] = rate_limit_rem
        return response

    # Registered AFTER security middleware so CORSMiddleware runs OUTERMOST on all responses
    allow_creds = "*" not in resolved_settings.cors_origins
    app_inst.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=allow_creds,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Request-ID"],
    )

    register_exception_handlers(app_inst)
    app_inst.include_router(api_v1_router, prefix=prefix)

    @app_inst.get("/", include_in_schema=False)
    def root_discovery() -> Dict[str, str]:
        return {
            "service": resolved_settings.app_name,
            "version": resolved_settings.app_version,
            "api_v1_prefix": prefix,
            "health_url": f"{prefix}/health",
            "docs_url": f"{prefix}/docs",
            "openapi_url": f"{prefix}/openapi.json",
        }

    return app_inst


app = create_app()
