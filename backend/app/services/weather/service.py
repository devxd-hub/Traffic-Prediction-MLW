"""Weather Storage Guarded Strictly Against Synthetic or Unverified Data (C12)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.models.telemetry import WeatherObservation
from backend.app.services._storage_utils import (
    StorageValidationError,
    finite_float_or_none,
    iso_utc,
    normalize_utc_dt,
    validate_optional_coords,
    verify_optional_road_exists,
)


@dataclass(frozen=True)
class WeatherObservationInput:
    location_name: str
    observed_at_utc: Any
    weather_condition: str
    source_provider: str
    precipitation_mm: Optional[float] = None
    visibility_m: Optional[float] = None
    road_id: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    is_synthetic: bool = False
    metadata: Optional[Dict[str, Any]] = None


def save_weather_observation(
    db: Session,
    rec: WeatherObservationInput,
    *,
    on_duplicate: str = "skip",
) -> Dict[str, Any]:
    """Store ONLY real verified external weather telemetry; rejects synthetic placeholders strictly."""
    if rec.is_synthetic or "synthetic" in str(rec.source_provider).lower() or "kaggle" in str(rec.source_provider).lower():
        raise StorageValidationError(
            "Refusing to persist synthetic/Kaggle scenario weather inputs into weather_observations (no live weather source)."
        )
    loc = str(rec.location_name or "").strip()
    prov = str(rec.source_provider or "").strip()
    cond = str(rec.weather_condition or "").strip()
    if not loc or not prov or not cond:
        raise StorageValidationError("location_name, source_provider, and weather_condition are required.")

    ts = normalize_utc_dt(rec.observed_at_utc, "observed_at_utc")
    precip = finite_float_or_none(rec.precipitation_mm, "precipitation_mm", allow_none=True)
    if precip is not None and precip < 0.0:
        raise StorageValidationError("precipitation_mm cannot be negative.")
    vis = finite_float_or_none(rec.visibility_m, "visibility_m", allow_none=True)
    if vis is not None and vis < 0.0:
        raise StorageValidationError("visibility_m cannot be negative.")
    lat, lon = validate_optional_coords(rec.latitude, rec.longitude)
    road_id = verify_optional_road_exists(db, rec.road_id)

    existing = db.scalars(
        select(WeatherObservation).where(
            WeatherObservation.source_provider == prov,
            WeatherObservation.location_name == loc,
            WeatherObservation.observed_at_utc == ts,
        )
    ).first()
    if existing is not None:
        if on_duplicate == "error":
            raise StorageValidationError(f"Duplicate weather observation for ({prov}, {loc}, {ts.isoformat()}).")
        return {"status": "SKIPPED_DUPLICATE", "weather_id": existing.weather_id}

    row = WeatherObservation(
        location_name=loc,
        road_id=road_id,
        observed_at_utc=ts,
        weather_condition=cond,
        precipitation_mm=precip,
        visibility_m=vis,
        source_provider=prov,
        latitude=lat,
        longitude=lon,
        metadata_json=dict(rec.metadata) if rec.metadata else None,
    )
    db.add(row)
    db.flush()
    return {"status": "INSERTED", "weather_id": row.weather_id}


def query_weather_observations(
    db: Session,
    *,
    location_name: Optional[str] = None,
    road_id: Optional[str] = None,
    start_utc: Optional[Any] = None,
    end_utc: Optional[Any] = None,
    limit: int = 100,
) -> Dict[str, Any]:
    """Return stored verified weather observations, or explicit UNAVAILABLE status when no source exists."""
    stmt = select(WeatherObservation)
    if location_name:
        stmt = stmt.where(WeatherObservation.location_name == location_name.strip())
    if road_id:
        stmt = stmt.where(WeatherObservation.road_id == road_id.strip())
    if start_utc is not None:
        stmt = stmt.where(WeatherObservation.observed_at_utc >= normalize_utc_dt(start_utc, "start_utc"))
    if end_utc is not None:
        stmt = stmt.where(WeatherObservation.observed_at_utc <= normalize_utc_dt(end_utc, "end_utc"))
    stmt = stmt.order_by(WeatherObservation.observed_at_utc.asc()).limit(max(1, int(limit)))

    rows = db.scalars(stmt).all()
    if not rows:
        return {
            "status": "UNAVAILABLE",
            "reason": "No verified meteorological observations stored for requested scope; ROADGUARD has no active weather feed.",
            "records": [],
        }

    return {
        "status": "OK",
        "records": [
            {
                "weather_id": r.weather_id,
                "location_name": r.location_name,
                "road_id": r.road_id,
                "observed_at_utc": iso_utc(r.observed_at_utc),
                "weather_condition": r.weather_condition,
                "precipitation_mm": r.precipitation_mm,
                "visibility_m": r.visibility_m,
                "source_provider": r.source_provider,
                "latitude": r.latitude,
                "longitude": r.longitude,
                "srid": r.srid,
                "metadata": r.metadata_json or {},
            }
            for r in rows
        ],
    }


def get_weather_coverage_status(db: Session) -> Dict[str, Any]:
    cnt = int(db.scalar(select(func.count()).select_from(WeatherObservation)) or 0)
    return {
        "status": "OK" if cnt > 0 else "UNAVAILABLE",
        "verified_observation_count": cnt,
        "external_feed_configured": False,
        "note": "Weather columns remain nullable/empty unless verified external meteorological records are ingested.",
    }
