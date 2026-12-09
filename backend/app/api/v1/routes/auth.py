"""Authentication Endpoints: Registration, Login, Current User & Logout/Revocation (C26)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.app.api.v1.deps import (
    get_current_user,
    get_request_db,
    get_request_settings,
)
from backend.app.core.config import Settings
from backend.app.core.exceptions import RoadguardAPIError, ServiceUnavailableError
from backend.app.core.logging import log_structured_event
from backend.app.core.security import AuthenticatedPrincipal, create_access_token
from backend.app.schemas.auth import (
    LogoutData,
    TokenData,
    UserLoginRequest,
    UserPublic,
    UserRegisterRequest,
)
from backend.app.schemas.common import APIResponse
from backend.app.services.auth import (
    AuthServiceError,
    authenticate_user,
    create_user_account,
    get_active_user_by_id,
    revoke_access_token,
)
from backend.app.services.auth.service import user_to_public_dict

from ._helpers import ok_envelope

router = APIRouter(prefix="/auth", tags=["Authentication & Security (C26)"])


@router.post(
    "/register",
    status_code=status.HTTP_201_CREATED,
    response_model=APIResponse[UserPublic],
    summary="C26: Register Standard ROADGUARD User Account",
)
def register_account(
    payload: UserRegisterRequest,
    request: Request,
    settings: Settings = Depends(get_request_settings),
    db: Session = Depends(get_request_db),
) -> APIResponse[UserPublic]:
    """Register a standard 'user' account; self-registration never grants admin role."""
    req_id = getattr(request.state, "request_id", None)
    if not settings.allow_self_registration:
        log_structured_event(
            "security.auth",
            event="AUTH_REGISTER_DISABLED",
            level=logging.WARNING,
            request_id=req_id,
            path=str(request.url.path),
            status_code=403,
            outcome="DENIED",
        )
        raise RoadguardAPIError(
            code="REGISTRATION_DISABLED",
            message="Self-registration is disabled; contact an administrator for account provisioning.",
            status_code=status.HTTP_403_FORBIDDEN,
        )

    try:
        user = create_user_account(
            db,
            email=payload.email,
            full_name=payload.full_name,
            password=payload.password,
            role="user",
        )
        db.commit()
        db.refresh(user)
    except AuthServiceError as exc:
        db.rollback()
        log_structured_event(
            "security.auth",
            event="AUTH_REGISTER_FAILED",
            level=logging.WARNING,
            request_id=req_id,
            path=str(request.url.path),
            status_code=exc.status_code,
            outcome="REJECTED",
            reason=str(exc),
        )
        raise RoadguardAPIError(code=exc.code, message=str(exc), status_code=exc.status_code) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        raise ServiceUnavailableError("database", "User registration failed; database unavailable.") from exc

    log_structured_event(
        "security.auth",
        event="AUTH_USER_REGISTERED",
        request_id=req_id,
        actor_id=user.user_id,
        role="user",
        path=str(request.url.path),
        status_code=201,
        outcome="SUCCESS",
    )
    return ok_envelope(
        request,
        UserPublic(**user_to_public_dict(user)),
        message="User account registered cleanly.",
    )


@router.post(
    "/login",
    response_model=APIResponse[TokenData],
    summary="C26: Authenticate User & Issue Signed Bearer JWT",
)
def login_user(
    payload: UserLoginRequest,
    request: Request,
    settings: Settings = Depends(get_request_settings),
    db: Session = Depends(get_request_db),
) -> APIResponse[TokenData]:
    """Authenticate credentials and issue time-bounded signed HS256 JWT access token."""
    req_id = getattr(request.state, "request_id", None)
    try:
        user = authenticate_user(db, email=payload.email, password=payload.password)
    except AuthServiceError as exc:
        log_structured_event(
            "security.auth",
            event="AUTH_LOGIN_FAILED",
            level=logging.WARNING,
            request_id=req_id,
            path=str(request.url.path),
            status_code=exc.status_code,
            outcome="DENIED",
            reason=exc.code,
        )
        raise RoadguardAPIError(
            code=exc.code,
            message=str(exc),
            status_code=exc.status_code,
            headers={"WWW-Authenticate": "Bearer"} if exc.status_code == 401 else None,
        ) from exc
    except SQLAlchemyError as exc:
        raise ServiceUnavailableError("database", "Authentication service database unavailable.") from exc

    token, jti, expires_at = create_access_token(
        user_id=user.user_id,
        role=user.role,
        settings=settings,
    )
    expires_sec = int(settings.jwt_access_token_expire_minutes) * 60
    log_structured_event(
        "security.auth",
        event="AUTH_LOGIN_SUCCESS",
        request_id=req_id,
        actor_id=user.user_id,
        role=user.role,
        path=str(request.url.path),
        status_code=200,
        outcome="SUCCESS",
        details={"jti": jti},
    )
    return ok_envelope(
        request,
        TokenData(
            access_token=token,
            token_type="bearer",
            expires_in_seconds=expires_sec,
            expires_at_utc=expires_at.isoformat(),
            user=UserPublic(**user_to_public_dict(user)),
        ),
        message="Authentication successful.",
    )


@router.get(
    "/me",
    response_model=APIResponse[UserPublic],
    summary="C26: Inspect Current Authenticated User Profile",
)
def get_me(
    request: Request,
    principal: AuthenticatedPrincipal = Depends(get_current_user),
    db: Session = Depends(get_request_db),
) -> APIResponse[UserPublic]:
    """Return active user metadata for validated Bearer JWT."""
    try:
        user = get_active_user_by_id(db, principal.user_id)
    except AuthServiceError as exc:
        raise RoadguardAPIError(code=exc.code, message=str(exc), status_code=exc.status_code) from exc
    except SQLAlchemyError as exc:
        raise ServiceUnavailableError("database", "Database unavailable.") from exc

    return ok_envelope(request, UserPublic(**user_to_public_dict(user)), message="Active authenticated profile.")


@router.post(
    "/logout",
    response_model=APIResponse[LogoutData],
    summary="C26: Logout & Revoke Current Bearer JWT",
)
def logout_user(
    request: Request,
    principal: AuthenticatedPrincipal = Depends(get_current_user),
    db: Session = Depends(get_request_db),
) -> APIResponse[LogoutData]:
    """Persist token JTI in revoked_tokens so subsequent requests with the token fail cleanly."""
    req_id = getattr(request.state, "request_id", None)
    if not principal.jti or not principal.token_expires_at:
        raise RoadguardAPIError(
            code="INVALID_TOKEN",
            message="Token revocation requires a valid JWT with jti and expiration.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    try:
        revoke_access_token(
            db,
            jti=principal.jti,
            user_id=principal.user_id,
            expires_at_utc=principal.token_expires_at,
        )
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise ServiceUnavailableError("database", "Token revocation store unavailable.") from exc

    log_structured_event(
        "security.auth",
        event="AUTH_LOGOUT_REVOKED",
        request_id=req_id,
        actor_id=principal.user_id,
        role=principal.role,
        path=str(request.url.path),
        status_code=200,
        outcome="SUCCESS",
        details={"jti": principal.jti},
    )
    return ok_envelope(
        request,
        LogoutData(revoked=True, user_id=principal.user_id),
        message="Access token revoked successfully.",
    )
