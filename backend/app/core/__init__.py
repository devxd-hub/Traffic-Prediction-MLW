"""ROADGUARD Core Configuration, Logging & Exception Handling (C1–C4)."""

from .config import PROJECT_ROOT, Settings, get_settings, reset_settings_cache
from .exceptions import (
    InvalidIdentifierError,
    RoadguardAPIError,
    ServiceUnavailableError,
    register_exception_handlers,
)
from .logging import configure_logging, get_logger, redact_url_credentials

__all__ = [
    "InvalidIdentifierError",
    "PROJECT_ROOT",
    "RoadguardAPIError",
    "ServiceUnavailableError",
    "Settings",
    "configure_logging",
    "get_logger",
    "get_settings",
    "redact_url_credentials",
    "register_exception_handlers",
    "reset_settings_cache",
]
