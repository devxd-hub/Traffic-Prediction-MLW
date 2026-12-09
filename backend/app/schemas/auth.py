"""Pydantic Schemas for Authentication, Token Issuance & Admin RBAC (C26–C27)."""

from __future__ import annotations

import re
from typing import Annotated, Any, Dict, List, Literal, Optional

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from backend.app.schemas.common import SafeIdentifier

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,63}$")


def _validate_email(val: str) -> str:
    if not isinstance(val, str):
        raise ValueError("Email must be a string.")
    s = val.strip().lower()
    if not s or len(s) > 255 or ".." in s or not _EMAIL_RE.match(s):
        raise ValueError("Invalid email address format.")
    return s


ValidEmail = Annotated[str, AfterValidator(_validate_email)]


class UserRegisterRequest(BaseModel):
    """Self-registration schema (`extra='forbid'` blocks privilege escalation like supplying `role='admin'`)."""

    model_config = ConfigDict(extra="forbid")

    email: ValidEmail
    full_name: str = Field(..., min_length=2, max_length=160)
    password: str = Field(..., min_length=10, max_length=128, repr=False)


class UserLoginRequest(BaseModel):
    """Login request credentials (`extra='forbid'`)."""

    model_config = ConfigDict(extra="forbid")

    email: ValidEmail
    password: str = Field(..., min_length=1, max_length=128, repr=False)


class UserPublic(BaseModel):
    """Sanitized public user account representation (never contains password hashes)."""

    model_config = ConfigDict(extra="forbid")

    user_id: str
    email: str
    full_name: str
    role: Literal["user", "admin"]
    is_active: bool
    created_at_utc: str


class TokenData(BaseModel):
    """Issued Bearer JWT access token payload."""

    model_config = ConfigDict(extra="forbid")

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in_seconds: int
    expires_at_utc: str
    user: UserPublic


class LogoutData(BaseModel):
    """Logout / token revocation confirmation."""

    model_config = ConfigDict(extra="forbid")

    revoked: bool = True
    user_id: str


class AdminCreateUserRequest(BaseModel):
    """Administrator user creation payload supporting explicit role assignment."""

    model_config = ConfigDict(extra="forbid")

    email: ValidEmail
    full_name: str = Field(..., min_length=2, max_length=160)
    password: str = Field(..., min_length=10, max_length=128, repr=False)
    role: Literal["user", "admin"] = "user"


class AdminUpdateRoleRequest(BaseModel):
    """Administrator RBAC role assignment payload."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "admin"]


class AdminUpdateStatusRequest(BaseModel):
    """Administrator account activation/deactivation payload."""

    model_config = ConfigDict(extra="forbid")

    is_active: bool


class AdminUserListData(BaseModel):
    """List of managed user accounts."""

    model_config = ConfigDict(extra="forbid")

    count: int
    users: List[UserPublic] = Field(default_factory=list)


class AdminSecurityAuditData(BaseModel):
    """Redacted backend security & operational status snapshot for administrators."""

    model_config = ConfigDict(extra="forbid")

    requested_by_user_id: SafeIdentifier
    auth_required: bool
    allow_self_registration: bool
    api_key_header_enabled: bool
    rate_limit_enabled: bool
    rate_limit_requests_per_minute: int
    rate_limit_auth_per_minute: int
    max_request_body_bytes: int
    total_users: int
    active_users: int
    revoked_tokens_count: int
    settings: Dict[str, Any] = Field(default_factory=dict)
