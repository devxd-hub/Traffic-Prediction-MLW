"""ROADGUARD Standardized API Request & Response Schemas (C4)."""

from .common import (
    APIResponse,
    ErrorDetail,
    ErrorResponse,
    FiniteFloat,
    ResponseMeta,
    SafeIdentifier,
    UTCTimestamp,
    parse_utc_timestamp,
    validate_identifier,
)
from .system import (
    ComponentStatus,
    FoundationValidationRequest,
    FoundationValidationResponse,
    HealthCheckData,
    SystemInfoData,
)

__all__ = [
    "APIResponse",
    "ComponentStatus",
    "ErrorDetail",
    "ErrorResponse",
    "FiniteFloat",
    "FoundationValidationRequest",
    "FoundationValidationResponse",
    "HealthCheckData",
    "ResponseMeta",
    "SafeIdentifier",
    "SystemInfoData",
    "UTCTimestamp",
    "parse_utc_timestamp",
    "validate_identifier",
]
