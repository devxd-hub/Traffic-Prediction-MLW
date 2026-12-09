"""Administrative User Provisioning, RBAC & Security Audit Endpoints (C27, C29)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Query, Request, status
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.app.api.v1.deps import get_request_db, get_request_settings, require_roles
from backend.app.core.config import Settings
from backend.app.core.exceptions import RoadguardAPIError, ServiceUnavailableError
from backend.app.core.logging import log_structured_event
from backend.app.core.security import AuthenticatedPrincipal
from backend.app.models.auth_and_ai import RevokedToken, User
from backend.app.schemas.auth import (
    AdminCreateUserRequest,
    AdminSecurityAuditData,
    AdminUpdateRoleRequest,
    AdminUpdateStatusRequest,
    AdminUserListData,
    UserPublic,
)
from backend.app.schemas.common import APIResponse, validate_identifier
from backend.app.services.auth import (
    AuthServiceError,
    create_user_account,
    list_user_accounts,
    update_user_role,
    update_user_status,
)
from backend.app.services.auth.service import user_to_public_dict

from ._helpers import ok_envelope

router = APIRouter(
    prefix="/admin",
    tags=["Administration & RBAC (C27)"],
)


@router.get(
    "/users",
    response_model=APIResponse[AdminUserListData],
    summary="C27: List User Accounts (Admin Only)",
)
def admin_list_users(
    request: Request,
    limit: int = Query(default=100, ge=1, le=500),
    admin_principal: AuthenticatedPrincipal = Depends(require_roles("admin")),
    db: Session = Depends(get_request_db),
) -> APIResponse[AdminUserListData]:
    """List registered user accounts (sanitized; password hashes omitted)."""
    try:
        rows = list_user_accounts(db, limit=limit)
    except SQLAlchemyError as exc:
        raise ServiceUnavailableError("database", "Unable to query users.") from exc

    return ok_envelope(
        request,
        AdminUserListData(count=len(rows), users=[UserPublic(**r) for r in rows]),
        message=f"Returned {len(rows)} user account(s).",
    )


@router.post(
    "/users",
    status_code=status.HTTP_201_CREATED,
    response_model=APIResponse[UserPublic],
    summary="C27: Provision User or Administrator Account (Admin Only)",
)
def admin_create_user(
    payload: AdminCreateUserRequest,
    request: Request,
    admin_principal: AuthenticatedPrincipal = Depends(require_roles("admin")),
    db: Session = Depends(get_request_db),
) -> APIResponse[UserPublic]:
    """Allow authenticated administrators to provision 'user' or 'admin' accounts."""
    req_id = getattr(request.state, "request_id", None)
    try:
        user = create_user_account(
            db,
            email=payload.email,
            full_name=payload.full_name,
            password=payload.password,
            role=payload.role,
        )
        db.commit()
        db.refresh(user)
    except AuthServiceError as exc:
        db.rollback()
        raise RoadguardAPIError(code=exc.code, message=str(exc), status_code=exc.status_code) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        raise ServiceUnavailableError("database", "Unable to create user account.") from exc

    log_structured_event(
        "security.admin",
        event="ADMIN_USER_CREATED",
        level=logging.INFO,
        request_id=req_id,
        actor_id=admin_principal.user_id,
        role=admin_principal.role,
        path=str(request.url.path),
        status_code=201,
        outcome="SUCCESS",
        details={"target_user_id": user.user_id, "assigned_role": user.role},
    )
    return ok_envelope(
        request,
        UserPublic(**user_to_public_dict(user)),
        message=f"Provisioned account '{user.user_id}' with role '{user.role}'.",
    )


@router.patch(
    "/users/{user_id}/role",
    response_model=APIResponse[UserPublic],
    summary="C27: Update User Role (Admin Only)",
)
def admin_change_role(
    user_id: str,
    payload: AdminUpdateRoleRequest,
    request: Request,
    admin_principal: AuthenticatedPrincipal = Depends(require_roles("admin")),
    db: Session = Depends(get_request_db),
) -> APIResponse[UserPublic]:
    """Assign 'user' or 'admin' role to an account (prevents accidental self-demotion)."""
    req_id = getattr(request.state, "request_id", None)
    try:
        clean_uid = validate_identifier(user_id)
    except ValueError as exc:
        raise RoadguardAPIError(
            code="INVALID_IDENTIFIER",
            message=str(exc),
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        ) from exc

    if clean_uid == admin_principal.user_id and payload.role != "admin":
        raise RoadguardAPIError(
            code="SELF_DEMOTION_BLOCKED",
            message="Administrators cannot demote their own active account.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    try:
        user = update_user_role(db, target_user_id=clean_uid, new_role=payload.role)
        db.commit()
        db.refresh(user)
    except AuthServiceError as exc:
        db.rollback()
        raise RoadguardAPIError(code=exc.code, message=str(exc), status_code=exc.status_code) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        raise ServiceUnavailableError("database", "Unable to update user role.") from exc

    log_structured_event(
        "security.admin",
        event="ADMIN_ROLE_UPDATED",
        level=logging.WARNING,
        request_id=req_id,
        actor_id=admin_principal.user_id,
        role=admin_principal.role,
        path=str(request.url.path),
        status_code=200,
        outcome="SUCCESS",
        details={"target_user_id": clean_uid, "new_role": user.role},
    )
    return ok_envelope(
        request,
        UserPublic(**user_to_public_dict(user)),
        message=f"Updated user '{clean_uid}' role to '{user.role}'.",
    )


@router.patch(
    "/users/{user_id}/status",
    response_model=APIResponse[UserPublic],
    summary="C27: Activate or Deactivate User Account (Admin Only)",
)
def admin_change_status(
    user_id: str,
    payload: AdminUpdateStatusRequest,
    request: Request,
    admin_principal: AuthenticatedPrincipal = Depends(require_roles("admin")),
    db: Session = Depends(get_request_db),
) -> APIResponse[UserPublic]:
    """Enable or disable user access (disabled accounts cannot log in or use existing JWTs)."""
    req_id = getattr(request.state, "request_id", None)
    try:
        clean_uid = validate_identifier(user_id)
    except ValueError as exc:
        raise RoadguardAPIError(
            code="INVALID_IDENTIFIER",
            message=str(exc),
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        ) from exc

    if clean_uid == admin_principal.user_id and not payload.is_active:
        raise RoadguardAPIError(
            code="SELF_DEACTIVATION_BLOCKED",
            message="Administrators cannot deactivate their own active account.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    try:
        user = update_user_status(db, target_user_id=clean_uid, is_active=payload.is_active)
        db.commit()
        db.refresh(user)
    except AuthServiceError as exc:
        db.rollback()
        raise RoadguardAPIError(code=exc.code, message=str(exc), status_code=exc.status_code) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        raise ServiceUnavailableError("database", "Unable to update account status.") from exc

    log_structured_event(
        "security.admin",
        event="ADMIN_STATUS_UPDATED",
        level=logging.WARNING,
        request_id=req_id,
        actor_id=admin_principal.user_id,
        role=admin_principal.role,
        path=str(request.url.path),
        status_code=200,
        outcome="SUCCESS",
        details={"target_user_id": clean_uid, "is_active": user.is_active},
    )
    return ok_envelope(
        request,
        UserPublic(**user_to_public_dict(user)),
        message=f"Set user '{clean_uid}' is_active={user.is_active}.",
    )


@router.get(
    "/system/audit",
    response_model=APIResponse[AdminSecurityAuditData],
    summary="C27/C29: Redacted Security & Auth Audit Summary (Admin Only)",
)
def admin_security_audit(
    request: Request,
    admin_principal: AuthenticatedPrincipal = Depends(require_roles("admin")),
    settings: Settings = Depends(get_request_settings),
    db: Session = Depends(get_request_db),
) -> APIResponse[AdminSecurityAuditData]:
    """Return non-secret security posture & account/revocation metrics for administrators."""
    try:
        total_users = int(db.scalar(select(func.count()).select_from(User)) or 0)
        active_users = int(db.scalar(select(func.count()).select_from(User).where(User.is_active.is_(True))) or 0)
        revoked_count = int(db.scalar(select(func.count()).select_from(RevokedToken)) or 0)
    except SQLAlchemyError as exc:
        raise ServiceUnavailableError("database", "Unable to query audit counts.") from exc

    return ok_envelope(
        request,
        AdminSecurityAuditData(
            requested_by_user_id=admin_principal.user_id,
            auth_required=settings.auth_required,
            allow_self_registration=settings.allow_self_registration,
            api_key_header_enabled=settings.api_key_header_enabled,
            rate_limit_enabled=settings.rate_limit_enabled,
            rate_limit_requests_per_minute=settings.rate_limit_requests_per_minute,
            rate_limit_auth_per_minute=settings.rate_limit_auth_per_minute,
            max_request_body_bytes=settings.max_request_body_bytes,
            total_users=total_users,
            active_users=active_users,
            revoked_tokens_count=revoked_count,
            settings=settings.safe_public_dict(),
        ),
        message="Administrative security audit summary.",
    )
