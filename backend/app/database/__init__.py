"""ROADGUARD Database & Connection Management Package (C5, C8, C9)."""

from __future__ import annotations

from typing import Dict

from backend.app.core.config import Settings
from backend.app.core.logging import redact_url_credentials
from .base import Base, NAMING_CONVENTION
from .session import (
    DatabaseConnectionError,
    DatabaseManager,
    build_engine,
    check_database_health,
    get_db,
    get_db_manager,
    reset_db_manager,
)


def inspect_database_configuration(settings: Settings) -> Dict[str, str]:
    """Return redacted database DSN summary cleanly."""
    raw_url = settings.database_url.strip()
    scheme = raw_url.split("://", 1)[0] if "://" in raw_url else "unknown"
    return {
        "scheme": scheme,
        "redacted_url": redact_url_credentials(raw_url),
        "implementation_stage": "SQLALCHEMY_ALEMBIC_READY (C5–C9)",
    }


__all__ = [
    "Base",
    "DatabaseConnectionError",
    "DatabaseManager",
    "NAMING_CONVENTION",
    "build_engine",
    "check_database_health",
    "get_db",
    "get_db_manager",
    "inspect_database_configuration",
    "reset_db_manager",
]
