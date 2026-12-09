"""Unified FastAPI Dependencies for Settings, DB, Authentication, RBAC & Orchestrator (C16–C29)."""

from __future__ import annotations

from datetime import datetime, timezone
import hmac
import logging
from typing import Callable, Generator, Optional

from fastapi import Depends, Header, Request, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.core.exceptions import RoadguardAPIError, ServiceUnavailableError
from backend.app.core.logging import log_structured_event
from backend.app.core.security import (
    AuthenticatedPrincipal,
    AuthenticationSecurityError,
    decode_access_token,
    normalize_role,
)
from backend.app.database import get_db_manager
from backend.app.intelligence.orchestrator import RoadguardOrchestrator
from backend.app.services.auth import AuthServiceError, get_active_user_by_id, is_token_revoked


def get_request_settings(request: Request) -> Settings:
    """Return active FastAPI app Settings instance."""
    return getattr(request.app.state, "settings", None) or get_settings()


def get_request_db(
    request: Request,
    settings: Settings = Depends(get_request_settings),
) -> Generator[Session, None, None]:
    """Yield a SQLAlchemy Session bound to the current app Settings database URL."""
    mgr = get_db_manager(settings)
    yield from mgr.dependency_session()


def _extract_bearer_token(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise RoadguardAPIError(
            code="INVALID_AUTH_HEADER",
            message="Authorization header must use 'Bearer <token>' scheme.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            headers={"WWW-Authenticate": "Bearer"},
        )
    return parts[1].strip()


def resolve_principal_optional(
    request: Request,
    settings: Settings = Depends(get_request_settings),
    db: Session = Depends(get_request_db),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> Optional[AuthenticatedPrincipal]:
    """Single unified credential resolver (Bearer JWT -> X-API-Key -> optional open dev)."""
    req_id = getattr(request.state, "request_id", None)
    bearer_token = _extract_bearer_token(authorization)

    if bearer_token is not None:
        try:
            claims = decode_access_token(bearer_token, settings)
            jti = str(claims["jti"])
            sub = str(claims["sub"])
            if is_token_revoked(db, jti):
                log_structured_event(
                    "security.auth",
                    event="AUTH_TOKEN_REVOKED",
                    level=logging.WARNING,
                    request_id=req_id,
                    actor_id=sub,
                    path=str(request.url.path),
                    status_code=401,
                    outcome="DENIED",
                )
                raise RoadguardAPIError(
                    code="TOKEN_REVOKED",
                    message="Access token has been revoked.",
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    headers={"WWW-Authenticate": "Bearer"},
                )
            user = get_active_user_by_id(db, sub)
            role = normalize_role(user.role)
            exp_dt = datetime.fromtimestamp(int(claims["exp"]), tz=timezone.utc)
            principal = AuthenticatedPrincipal(
                user_id=user.user_id,
                role=role,
                auth_method="bearer_jwt",
                email=user.email,
                jti=jti,
                token_expires_at=exp_dt,
            )
            request.state.principal = principal
            return principal
        except AuthenticationSecurityError as exc:
            log_structured_event(
                "security.auth",
                event=f"AUTH_{exc.code}",
                level=logging.WARNING,
                request_id=req_id,
                path=str(request.url.path),
                status_code=401,
                outcome="DENIED",
                reason=str(exc),
            )
            raise RoadguardAPIError(
                code=exc.code,
                message=str(exc),
                status_code=status.HTTP_401_UNAUTHORIZED,
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc
        except AuthServiceError as exc:
            raise RoadguardAPIError(
                code=exc.code,
                message=str(exc),
                status_code=status.HTTP_401_UNAUTHORIZED,
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc
        except SQLAlchemyError as exc:
            raise ServiceUnavailableError(
                "database",
                "Authentication store unavailable or database migrations not applied.",
            ) from exc

    if settings.api_key_header_enabled:
        expected = (settings.api_access_key or "").strip()
        provided = (x_api_key or "").strip()
        if provided and expected and hmac.compare_digest(provided, expected):
            principal = AuthenticatedPrincipal(
                user_id="api_key_client",
                role="user",
                auth_method="api_key",
            )
            request.state.principal = principal
            return principal
        log_structured_event(
            "security.auth",
            event="AUTH_API_KEY_FAILED",
            level=logging.WARNING,
            request_id=req_id,
            path=str(request.url.path),
            status_code=401,
            outcome="DENIED",
        )
        raise RoadguardAPIError(
            code="UNAUTHORIZED",
            message="Missing or invalid authentication credentials (Bearer token or X-API-Key).",
            status_code=status.HTTP_401_UNAUTHORIZED,
            headers={"WWW-Authenticate": "Bearer"},
        )

    if settings.auth_required:
        log_structured_event(
            "security.auth",
            event="AUTH_CREDENTIALS_MISSING",
            level=logging.WARNING,
            request_id=req_id,
            path=str(request.url.path),
            status_code=401,
            outcome="DENIED",
        )
        raise RoadguardAPIError(
            code="UNAUTHORIZED",
            message="Authentication credentials are required.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            headers={"WWW-Authenticate": "Bearer"},
        )

    return None


def require_api_key(
    principal: Optional[AuthenticatedPrincipal] = Depends(resolve_principal_optional),
) -> Optional[AuthenticatedPrincipal]:
    """Unified endpoint access dependency enforcing auth_required / api_key_header / valid JWT."""
    return principal


def get_current_user(
    request: Request,
    principal: Optional[AuthenticatedPrincipal] = Depends(resolve_principal_optional),
) -> AuthenticatedPrincipal:
    """Strictly require an authenticated user principal (never allows anonymous access)."""
    if principal is None or principal.auth_method != "bearer_jwt":
        req_id = getattr(request.state, "request_id", None)
        log_structured_event(
            "security.auth",
            event="AUTH_BEARER_REQUIRED",
            level=logging.WARNING,
            request_id=req_id,
            path=str(request.url.path),
            status_code=401,
            outcome="DENIED",
        )
        raise RoadguardAPIError(
            code="UNAUTHORIZED",
            message="Valid Bearer access token is required.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            headers={"WWW-Authenticate": "Bearer"},
        )
    return principal


def require_roles(*allowed_roles: str) -> Callable[..., AuthenticatedPrincipal]:
    """Server-side RBAC role guard enforcing allowed roles ('user', 'admin')."""
    normalized_allowed = {normalize_role(r) for r in allowed_roles}

    def _guard(
        request: Request,
        principal: AuthenticatedPrincipal = Depends(get_current_user),
    ) -> AuthenticatedPrincipal:
        if principal.role not in normalized_allowed:
            req_id = getattr(request.state, "request_id", None)
            log_structured_event(
                "security.rbac",
                event="RBAC_FORBIDDEN",
                level=logging.WARNING,
                request_id=req_id,
                actor_id=principal.user_id,
                role=principal.role,
                path=str(request.url.path),
                status_code=403,
                outcome="DENIED",
                details={"required_roles": sorted(normalized_allowed)},
            )
            raise RoadguardAPIError(
                code="FORBIDDEN",
                message="Insufficient permissions for this operation.",
                status_code=status.HTTP_403_FORBIDDEN,
            )
        return principal

    return _guard


def get_orchestrator(request: Request) -> RoadguardOrchestrator:
    """Return app-scoped RoadguardOrchestrator preserving SessionContextStore across requests."""
    orch = getattr(request.app.state, "orchestrator", None)
    if orch is None:
        orch = RoadguardOrchestrator()
        request.app.state.orchestrator = orch
    return orch
