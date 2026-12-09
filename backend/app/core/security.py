"""Cryptographic Password Hashing, Signed JWT Tokens, RBAC Roles & Rate Limiting (C26–C28)."""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import secrets
import threading
import time
from typing import Any, Deque, Dict, Optional, Tuple
import uuid

import jwt

from backend.app.core.config import Settings

VALID_ROLES: Tuple[str, ...] = ("user", "admin")

_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32


class AuthenticationSecurityError(ValueError):
    """Raised when credentials, password policy, or JWT validation fails."""

    def __init__(self, message: str, *, code: str = "UNAUTHORIZED") -> None:
        super().__init__(message)
        self.code = code


def normalize_role(role: Optional[str]) -> str:
    """Normalize role labels consistently ('analyst' legacy default maps to 'user')."""
    val = str(role or "user").strip().lower()
    if val == "analyst":
        return "user"
    if val not in VALID_ROLES:
        raise ValueError(f"Unsupported role '{role}'. Allowed roles: {VALID_ROLES}.")
    return val


def validate_password_strength(password: str) -> None:
    """Enforce baseline password policy without storing or logging raw input."""
    if not isinstance(password, str):
        raise AuthenticationSecurityError("Password must be a string.", code="WEAK_PASSWORD")
    if "\x00" in password:
        raise AuthenticationSecurityError("Password cannot contain null bytes.", code="WEAK_PASSWORD")
    if len(password) < 10 or len(password) > 128:
        raise AuthenticationSecurityError(
            "Password must be between 10 and 128 characters.",
            code="WEAK_PASSWORD",
        )
    has_letter = any(ch.isalpha() for ch in password)
    has_digit_or_sym = any((ch.isdigit() or not ch.isalnum()) for ch in password)
    if not (has_letter and has_digit_or_sym):
        raise AuthenticationSecurityError(
            "Password must contain at least one letter and one digit or symbol.",
            code="WEAK_PASSWORD",
        )


def hash_password(password: str) -> str:
    """Hash password with per-user 16-byte CSPRNG salt and stdlib scrypt."""
    if not password:
        raise AuthenticationSecurityError("Password cannot be empty.", code="WEAK_PASSWORD")
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    salt_b64 = base64.urlsafe_b64encode(salt).decode("ascii")
    digest_b64 = base64.urlsafe_b64encode(digest).decode("ascii")
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt_b64}${digest_b64}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification against scrypt hash format."""
    if not isinstance(password, str) or not isinstance(stored_hash, str):
        return False
    parts = stored_hash.split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n_val = int(parts[1])
        r_val = int(parts[2])
        p_val = int(parts[3])
        salt = base64.urlsafe_b64decode(parts[4].encode("ascii"))
        expected = base64.urlsafe_b64decode(parts[5].encode("ascii"))
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n_val,
            r=r_val,
            p=p_val,
            dklen=len(expected),
        )
        return hmac.compare_digest(derived, expected)
    except Exception:
        return False


_DUMMY_HASH = hash_password("RoadguardTimingPad!2026")


def verify_dummy_password() -> None:
    """Equalize scrypt cost when an email does not exist to prevent user enumeration."""
    verify_password("RoadguardDummyProbe!2026", _DUMMY_HASH)


def create_access_token(
    *,
    user_id: str,
    role: str,
    settings: Settings,
    expires_delta_seconds: Optional[int] = None,
) -> Tuple[str, str, datetime]:
    """Mint signed HS256 JWT access token with unique jti & explicit exp."""
    norm_role = normalize_role(role)
    now = datetime.now(timezone.utc)
    ttl_sec = (
        int(expires_delta_seconds)
        if expires_delta_seconds is not None
        else int(settings.jwt_access_token_expire_minutes) * 60
    )
    expires_at = now + timedelta(seconds=ttl_sec)
    jti = uuid.uuid4().hex
    claims: Dict[str, Any] = {
        "sub": str(user_id),
        "role": norm_role,
        "jti": jti,
        "type": "access",
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    token = jwt.encode(claims, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)
    return token, jti, expires_at


def decode_access_token(token: str, settings: Settings) -> Dict[str, Any]:
    """Validate JWT signature, algorithm pinning, expiration, and required claims."""
    if not isinstance(token, str) or not token.strip():
        raise AuthenticationSecurityError("Empty bearer token.", code="INVALID_TOKEN")
    try:
        payload = jwt.decode(
            token.strip(),
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "role", "jti", "exp", "iat"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationSecurityError("Access token has expired.", code="TOKEN_EXPIRED") from exc
    except jwt.InvalidTokenError as exc:
        raise AuthenticationSecurityError("Invalid or tampered access token.", code="INVALID_TOKEN") from exc

    if payload.get("type") != "access":
        raise AuthenticationSecurityError("Invalid token type.", code="INVALID_TOKEN")
    return payload


@dataclass(frozen=True)
class AuthenticatedPrincipal:
    """Verified caller identity attached to authenticated FastAPI routes."""

    user_id: str
    role: str
    auth_method: str  # "bearer_jwt" | "api_key"
    email: Optional[str] = None
    jti: Optional[str] = None
    token_expires_at: Optional[datetime] = None


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by (bucket, client_key)."""

    def __init__(self, *, window_seconds: int = 60) -> None:
        self._window = float(max(1, window_seconds))
        self._events: Dict[Tuple[str, str], Deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, bucket: str, client_key: str, *, limit: int) -> Tuple[bool, int, int]:
        """Record request if allowed; return (allowed, remaining, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - self._window
        key = (bucket, client_key)
        with self._lock:
            dq = self._events.get(key)
            if dq is None:
                dq = deque()
                self._events[key] = dq
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, int(dq[0] + self._window - now) + 1)
                return False, 0, retry_after
            dq.append(now)
            remaining = max(0, limit - len(dq))
            return True, remaining, 0
