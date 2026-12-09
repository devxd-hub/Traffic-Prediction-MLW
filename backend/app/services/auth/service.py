"""User Registration, Scrypt Credential Verification, Role Management & Token Revocation (C26–C27)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.security import (
    AuthenticationSecurityError,
    hash_password,
    normalize_role,
    validate_password_strength,
    verify_dummy_password,
    verify_password,
)
from backend.app.models.auth_and_ai import RevokedToken, User
from backend.app.services._storage_utils import iso_utc


class AuthServiceError(ValueError):
    """Domain-level authentication or authorization failure mapped cleanly by HTTP routes."""

    def __init__(self, message: str, *, code: str = "AUTH_ERROR", status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def user_to_public_dict(user: User) -> Dict[str, Any]:
    """Serialize user without ever exposing hashed_password."""
    return {
        "user_id": user.user_id,
        "email": user.email,
        "full_name": user.full_name,
        "role": normalize_role(user.role),
        "is_active": bool(user.is_active),
        "created_at_utc": iso_utc(user.created_at_utc),
    }


def create_user_account(
    db: Session,
    *,
    email: str,
    full_name: str,
    password: str,
    role: str = "user",
) -> User:
    """Create a user account with scrypt salted hash; prevents duplicate email registration."""
    norm_email = email.strip().lower()
    clean_name = full_name.strip()
    if not clean_name or len(clean_name) > 160:
        raise AuthServiceError("full_name must be 1..160 characters.", code="VALIDATION_ERROR", status_code=422)

    try:
        validate_password_strength(password)
        norm_role = normalize_role(role)
    except AuthenticationSecurityError as exc:
        raise AuthServiceError(str(exc), code=exc.code, status_code=422) from exc
    except ValueError as exc:
        raise AuthServiceError(str(exc), code="INVALID_ROLE", status_code=422) from exc

    existing = db.scalars(select(User).where(User.email == norm_email)).first()
    if existing is not None:
        raise AuthServiceError("An account with this email already exists.", code="EMAIL_EXISTS", status_code=409)

    user = User(
        user_id=f"usr_{uuid.uuid4().hex[:20]}",
        email=norm_email,
        full_name=clean_name,
        role=norm_role,
        hashed_password=hash_password(password),
        is_active=True,
    )
    db.add(user)
    db.flush()
    return user


def authenticate_user(db: Session, *, email: str, password: str) -> User:
    """Verify email/password using constant-time hashing and active account check."""
    norm_email = email.strip().lower()
    user = db.scalars(select(User).where(User.email == norm_email)).first()
    if user is None:
        verify_dummy_password()
        raise AuthServiceError("Invalid email or password.", code="INVALID_CREDENTIALS", status_code=401)

    if not verify_password(password, user.hashed_password):
        raise AuthServiceError("Invalid email or password.", code="INVALID_CREDENTIALS", status_code=401)

    if not user.is_active:
        raise AuthServiceError("User account is deactivated.", code="ACCOUNT_INACTIVE", status_code=403)

    return user


def get_active_user_by_id(db: Session, user_id: str) -> User:
    user = db.get(User, user_id)
    if user is None:
        raise AuthServiceError("User account no longer exists.", code="UNAUTHORIZED", status_code=401)
    if not user.is_active:
        raise AuthServiceError("User account is deactivated.", code="ACCOUNT_INACTIVE", status_code=401)
    return user


def revoke_access_token(
    db: Session,
    *,
    jti: str,
    user_id: str,
    expires_at_utc: datetime,
) -> None:
    """Persist token JTI in revoked_tokens idempotently."""
    existing = db.get(RevokedToken, jti)
    if existing is not None:
        return
    exp_norm = (
        expires_at_utc.replace(tzinfo=timezone.utc)
        if expires_at_utc.tzinfo is None
        else expires_at_utc.astimezone(timezone.utc)
    )
    db.add(
        RevokedToken(
            jti=jti,
            user_id=user_id,
            expires_at_utc=exp_norm,
        )
    )
    db.flush()


def is_token_revoked(db: Session, jti: str) -> bool:
    return db.get(RevokedToken, jti) is not None


def list_user_accounts(db: Session, *, limit: int = 100) -> List[Dict[str, Any]]:
    rows = db.scalars(select(User).order_by(User.created_at_utc.desc()).limit(limit)).all()
    return [user_to_public_dict(u) for u in rows]


def update_user_role(db: Session, *, target_user_id: str, new_role: str) -> User:
    user = db.get(User, target_user_id)
    if user is None:
        raise AuthServiceError(f"User '{target_user_id}' not found.", code="NOT_FOUND", status_code=404)
    try:
        user.role = normalize_role(new_role)
    except ValueError as exc:
        raise AuthServiceError(str(exc), code="INVALID_ROLE", status_code=422) from exc
    db.flush()
    return user


def update_user_status(db: Session, *, target_user_id: str, is_active: bool) -> User:
    user = db.get(User, target_user_id)
    if user is None:
        raise AuthServiceError(f"User '{target_user_id}' not found.", code="NOT_FOUND", status_code=404)
    user.is_active = bool(is_active)
    db.flush()
    return user
