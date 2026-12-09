"""Shared Validation & Serialization Helpers Across ROADGUARD Data Storage Services (C11–C15)."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Optional

from sqlalchemy.orm import Session

from backend.app.models.road import RoadSegment
from backend.app.services.geo.spatial import validate_wgs84_point


class StorageValidationError(ValueError):
    """Raised when incoming telemetry, prediction, accident, or explanation records fail integrity checks."""


def iso_utc(dt: Optional[datetime]) -> Optional[str]:
    """Serialize any naive or tz-aware datetime consistently as UTC ISO-8601 (+00:00)."""
    if dt is None:
        return None
    norm = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return norm.isoformat()


def normalize_utc_dt(value: Any, field_name: str = "timestamp") -> datetime:
    """Parse string or datetime strictly into timezone-aware UTC datetime."""
    if value is None or isinstance(value, bool):
        raise StorageValidationError(f"Missing or invalid {field_name}: {value!r}.")
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise StorageValidationError(f"Empty {field_name} string is not allowed.")
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError as exc:
            raise StorageValidationError(f"Invalid ISO-8601 {field_name} '{raw}': {exc}") from exc
    else:
        raise StorageValidationError(f"Unsupported {field_name} type: {type(value).__name__}.")
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def finite_float_or_none(value: Any, field_name: str, *, allow_none: bool = True) -> Optional[float]:
    if value is None:
        if allow_none:
            return None
        raise StorageValidationError(f"Required numeric field '{field_name}' cannot be None.")
    if isinstance(value, bool):
        raise StorageValidationError(f"Field '{field_name}' cannot be boolean.")
    try:
        fv = float(value)
    except (TypeError, ValueError) as exc:
        raise StorageValidationError(f"Invalid float for '{field_name}': {value!r}.") from exc
    if not math.isfinite(fv):
        raise StorageValidationError(f"Field '{field_name}' must be finite, got {value!r}.")
    return fv


def validate_optional_coords(lat: Optional[float], lon: Optional[float]) -> tuple[Optional[float], Optional[float]]:
    if lat is None and lon is None:
        return None, None
    if lat is None or lon is None:
        raise StorageValidationError("Both latitude and longitude must be provided together (or both None).")
    return validate_wgs84_point(lat, lon)


def verify_optional_road_exists(db: Session, road_id: Optional[str]) -> Optional[str]:
    if road_id is None:
        return None
    rid = str(road_id).strip()
    if not rid:
        return None
    if db.get(RoadSegment, rid) is None:
        raise StorageValidationError(f"Referenced road_id '{rid}' does not exist in road_segments.")
    return rid
