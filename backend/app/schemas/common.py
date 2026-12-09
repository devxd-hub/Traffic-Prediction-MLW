"""Common Envelope Schemas & Reusable Field Validators for Identifiers, Timestamps & Numbers (C4)."""

from __future__ import annotations

from datetime import datetime, timezone
import math
import re
from typing import Annotated, Any, Dict, Generic, List, Optional, TypeVar

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field

T = TypeVar("T")

_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


def validate_identifier(value: str) -> str:
    """Reject empty strings, path traversal sequences (`..`, `/`, `\\`), and control characters."""
    if not isinstance(value, str):
        raise ValueError("Identifier must be a string.")
    s = value.strip()
    if not s:
        raise ValueError("Identifier cannot be empty or whitespace.")
    if ".." in s or "/" in s or "\\" in s:
        raise ValueError("Identifier cannot contain path separators or '..'.")
    if not _IDENTIFIER_RE.match(s):
        raise ValueError("Identifier must match ^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$.")
    return s


def parse_utc_timestamp(value: Any) -> str:
    """Validate ISO-8601 timestamp string or datetime and normalize strictly to UTC ISO-8601 (+00:00)."""
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError("Timestamp string cannot be empty.")
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"Invalid ISO-8601 timestamp '{raw}'.") from exc
    else:
        raise ValueError("Timestamp must be an ISO-8601 string or datetime object.")

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.isoformat()


def validate_finite_float(value: Any) -> float:
    """Reject booleans, NaN, and +/-Infinity on numeric API fields."""
    if isinstance(value, bool):
        raise ValueError("Numeric field cannot be boolean.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Numeric field must be finite, got {value!r}.")
    return fval


SafeIdentifier = Annotated[str, AfterValidator(validate_identifier)]
UTCTimestamp = Annotated[str, AfterValidator(parse_utc_timestamp)]
FiniteFloat = Annotated[float, BeforeValidator(validate_finite_float)]


class ResponseMeta(BaseModel):
    """Consistent response metadata attached to every ROADGUARD API payload."""

    model_config = ConfigDict(extra="forbid")

    api_version: str = "v1"
    timestamp_utc: UTCTimestamp
    request_id: Optional[str] = None

    @classmethod
    def now(cls, *, request_id: Optional[str] = None, api_version: str = "v1") -> "ResponseMeta":
        return cls(
            api_version=api_version,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            request_id=request_id,
        )


class APIResponse(BaseModel, Generic[T]):
    """Unified success response envelope for `/api/v1` endpoints."""

    model_config = ConfigDict(extra="forbid")

    success: bool = True
    status: str = "OK"
    data: Optional[T] = None
    message: Optional[str] = None
    meta: ResponseMeta


class ErrorDetail(BaseModel):
    """Structured error payload ensuring consistent programmatic client handling."""

    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    status_code: int = Field(..., ge=400, le=599)
    details: List[Dict[str, Any]] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    """Unified failure envelope returned by global exception and validation handlers."""

    model_config = ConfigDict(extra="forbid")

    success: bool = False
    status: str = "ERROR"
    error: ErrorDetail
    meta: ResponseMeta
