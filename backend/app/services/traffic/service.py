"""Traffic Telemetry Persistence & Time-Window Retrieval (C11)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models.telemetry import TrafficObservation
from backend.app.services._storage_utils import (
    StorageValidationError,
    finite_float_or_none,
    iso_utc,
    normalize_utc_dt,
    validate_optional_coords,
    verify_optional_road_exists,
)


@dataclass(frozen=True)
class TrafficObservationInput:
    dataset_id: str
    sensor_id: str
    observed_at_utc: Any
    traffic_speed_mph: Optional[float]
    measurement_unit: str = "mph"
    source_name: str = "harmonized_telemetry"
    road_id: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None


def _row_to_dict(row: TrafficObservation) -> Dict[str, Any]:
    return {
        "observation_id": row.observation_id,
        "dataset_id": row.dataset_id,
        "sensor_id": row.sensor_id,
        "road_id": row.road_id,
        "observed_at_utc": iso_utc(row.observed_at_utc),
        "traffic_speed_mph": row.traffic_speed_mph,
        "measurement_unit": row.measurement_unit,
        "source_name": row.source_name,
        "is_outage_zero": bool(row.is_outage_zero),
        "latitude": row.latitude,
        "longitude": row.longitude,
        "srid": row.srid,
        "metadata": row.metadata_json or {},
    }


def save_traffic_observations(
    db: Session,
    records: Sequence[TrafficObservationInput],
    *,
    on_duplicate: str = "skip",  # skip | update | error
) -> Dict[str, Any]:
    """Persist validated traffic observations without inventing missing road IDs or speeds."""
    if on_duplicate not in ("skip", "update", "error"):
        raise StorageValidationError(f"Unsupported on_duplicate='{on_duplicate}'.")

    inserted = 0
    updated = 0
    skipped_duplicates = 0
    saved_ids: List[int] = []

    for rec in records:
        ds = str(rec.dataset_id or "").strip()
        sid = str(rec.sensor_id or "").strip()
        if not ds or not sid:
            raise StorageValidationError("dataset_id and sensor_id must be non-empty.")
        ts = normalize_utc_dt(rec.observed_at_utc, "observed_at_utc")
        spd = finite_float_or_none(rec.traffic_speed_mph, "traffic_speed_mph", allow_none=True)
        if spd is not None and spd < 0.0:
            raise StorageValidationError(f"traffic_speed_mph cannot be negative, got {spd}.")
        lat, lon = validate_optional_coords(rec.latitude, rec.longitude)
        road_id = verify_optional_road_exists(db, rec.road_id)
        outage_flag = 1 if (spd is not None and spd == 0.0) else 0

        existing = db.scalars(
            select(TrafficObservation).where(
                TrafficObservation.dataset_id == ds,
                TrafficObservation.sensor_id == sid,
                TrafficObservation.observed_at_utc == ts,
            )
        ).first()

        if existing is not None:
            if on_duplicate == "error":
                raise StorageValidationError(f"Duplicate traffic observation for ({ds}, {sid}, {ts.isoformat()}).")
            if on_duplicate == "skip":
                skipped_duplicates += 1
                saved_ids.append(existing.observation_id)
                continue
            existing.traffic_speed_mph = spd
            existing.is_outage_zero = outage_flag
            existing.road_id = road_id
            existing.measurement_unit = rec.measurement_unit.strip() or "mph"
            existing.source_name = rec.source_name.strip() or "harmonized_telemetry"
            existing.latitude = lat
            existing.longitude = lon
            existing.metadata_json = dict(rec.metadata) if rec.metadata else None
            db.flush()
            updated += 1
            saved_ids.append(existing.observation_id)
            continue

        row = TrafficObservation(
            dataset_id=ds,
            sensor_id=sid,
            road_id=road_id,
            observed_at_utc=ts,
            traffic_speed_mph=spd,
            measurement_unit=rec.measurement_unit.strip() or "mph",
            source_name=rec.source_name.strip() or "harmonized_telemetry",
            is_outage_zero=outage_flag,
            latitude=lat,
            longitude=lon,
            metadata_json=dict(rec.metadata) if rec.metadata else None,
        )
        db.add(row)
        db.flush()
        inserted += 1
        saved_ids.append(row.observation_id)

    return {
        "inserted": inserted,
        "updated": updated,
        "skipped_duplicates": skipped_duplicates,
        "observation_ids": saved_ids,
    }


def query_traffic_observations(
    db: Session,
    *,
    dataset_id: Optional[str] = None,
    sensor_id: Optional[str] = None,
    road_id: Optional[str] = None,
    start_utc: Optional[Any] = None,
    end_utc: Optional[Any] = None,
    limit: int = 200,
) -> List[Dict[str, Any]]:
    """Retrieve historical traffic observations sorted chronologically."""
    stmt = select(TrafficObservation)
    if dataset_id:
        stmt = stmt.where(TrafficObservation.dataset_id == dataset_id.strip())
    if sensor_id:
        stmt = stmt.where(TrafficObservation.sensor_id == sensor_id.strip())
    if road_id:
        stmt = stmt.where(TrafficObservation.road_id == road_id.strip())
    if start_utc is not None:
        stmt = stmt.where(TrafficObservation.observed_at_utc >= normalize_utc_dt(start_utc, "start_utc"))
    if end_utc is not None:
        stmt = stmt.where(TrafficObservation.observed_at_utc <= normalize_utc_dt(end_utc, "end_utc"))
    stmt = stmt.order_by(TrafficObservation.observed_at_utc.asc()).limit(max(1, int(limit)))
    return [_row_to_dict(r) for r in db.scalars(stmt).all()]
