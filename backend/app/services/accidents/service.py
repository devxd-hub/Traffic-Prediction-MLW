"""Accident Record Persistence Preserving Provenance & Nullable Road/GPS Fields (C13)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models.telemetry import AccidentRecord
from backend.app.services._storage_utils import (
    StorageValidationError,
    iso_utc,
    normalize_utc_dt,
    validate_optional_coords,
    verify_optional_road_exists,
)


@dataclass(frozen=True)
class AccidentRecordInput:
    source_record_key: str
    source_dataset: str
    city_or_state: str
    report_year: Optional[int] = None
    road_id: Optional[str] = None
    occurred_at_utc: Optional[Any] = None
    accidents_count: Optional[int] = None
    fatalities_count: Optional[int] = None
    severity_label: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    attributes: Optional[Dict[str, Any]] = None


def _to_dict(row: AccidentRecord) -> Dict[str, Any]:
    return {
        "accident_id": row.accident_id,
        "source_record_key": row.source_record_key,
        "source_dataset": row.source_dataset,
        "city_or_state": row.city_or_state,
        "report_year": row.report_year,
        "road_id": row.road_id,
        "occurred_at_utc": iso_utc(row.occurred_at_utc),
        "accidents_count": row.accidents_count,
        "fatalities_count": row.fatalities_count,
        "severity_label": row.severity_label,
        "latitude": row.latitude,
        "longitude": row.longitude,
        "srid": row.srid,
        "attributes": row.attributes_json or {},
    }


def save_accident_records(
    db: Session,
    records: Sequence[AccidentRecordInput],
    *,
    on_duplicate: str = "skip",
) -> Dict[str, Any]:
    """Store accident records cleanly preserving missing road/GPS as None (never synthesized)."""
    inserted = 0
    skipped_duplicates = 0
    ids: List[int] = []

    for rec in records:
        key = str(rec.source_record_key or "").strip()
        ds = str(rec.source_dataset or "").strip()
        loc = str(rec.city_or_state or "").strip()
        if not key or not ds or not loc:
            raise StorageValidationError("source_record_key, source_dataset, and city_or_state are required.")

        ts = normalize_utc_dt(rec.occurred_at_utc, "occurred_at_utc") if rec.occurred_at_utc is not None else None
        lat, lon = validate_optional_coords(rec.latitude, rec.longitude)
        road_id = verify_optional_road_exists(db, rec.road_id)

        existing = db.scalars(select(AccidentRecord).where(AccidentRecord.source_record_key == key)).first()
        if existing is not None:
            if on_duplicate == "error":
                raise StorageValidationError(f"Duplicate accident source_record_key '{key}'.")
            skipped_duplicates += 1
            ids.append(existing.accident_id)
            continue

        row = AccidentRecord(
            source_record_key=key,
            source_dataset=ds,
            city_or_state=loc,
            report_year=int(rec.report_year) if rec.report_year is not None else None,
            road_id=road_id,
            occurred_at_utc=ts,
            accidents_count=int(rec.accidents_count) if rec.accidents_count is not None else None,
            fatalities_count=int(rec.fatalities_count) if rec.fatalities_count is not None else None,
            severity_label=rec.severity_label,
            latitude=lat,
            longitude=lon,
            attributes_json=dict(rec.attributes) if rec.attributes else None,
        )
        db.add(row)
        db.flush()
        inserted += 1
        ids.append(row.accident_id)

    return {"inserted": inserted, "skipped_duplicates": skipped_duplicates, "accident_ids": ids}


def ingest_morth_city_risk_csv(db: Session, csv_path: Path) -> Dict[str, Any]:
    """Load real MoRTH 2024 city accident records preserving road_id=None and full provenance."""
    if not csv_path.exists():
        raise FileNotFoundError(f"MoRTH city risk CSV missing: {csv_path}")
    df = pd.read_csv(csv_path)
    items: List[AccidentRecordInput] = []
    for _, r in df.iterrows():
        city = str(r["City"]).strip()
        has_valid_coords = bool(int(r.get("is_valid_coordinates") or 0) == 1) and pd.notna(r.get("latitude")) and pd.notna(r.get("longitude"))
        lat_val = float(r["latitude"]) if has_valid_coords else None
        lon_val = float(r["longitude"]) if has_valid_coords else None
        items.append(
            AccidentRecordInput(
                source_record_key=f"morth_2024_city::{city.lower()}",
                source_dataset="indian_city_annual_risk_profile.csv",
                city_or_state=city,
                report_year=2024,
                road_id=None,
                occurred_at_utc=None,
                accidents_count=int(r["accidents_2024"]),
                fatalities_count=int(r["fatalities_2024"]),
                latitude=lat_val,
                longitude=lon_val,
                attributes={
                    "coordinate_granularity": "city_centroid" if has_valid_coords else "none",
                    "accidents_2023": int(r["accidents_2023"]) if pd.notna(r.get("accidents_2023")) else None,
                    "injuries_2024": int(r["injuries_2024"]) if pd.notna(r.get("injuries_2024")) else None,
                    "fatality_per_100_accidents_2024": float(r["fatality_per_100_accidents_2024"]) if pd.notna(r.get("fatality_per_100_accidents_2024")) else None,
                    "overspeeding_share_pct": float(r["overspeeding_share_pct"]) if pd.notna(r.get("overspeeding_share_pct")) else None,
                    "drunk_driving_share_pct": float(r["drunk_driving_share_pct"]) if pd.notna(r.get("drunk_driving_share_pct")) else None,
                    "relative_city_burden_index": float(r["relative_city_burden_index"]) if pd.notna(r.get("relative_city_burden_index")) else None,
                },
            )
        )
    return save_accident_records(db, items, on_duplicate="skip")


def ingest_morth_state_accidents_csv(
    db: Session,
    accidents_csv_path: Path,
    fatalities_csv_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load real MoRTH 2024 state/UT accident & fatality records preserving road_id=None."""
    if not accidents_csv_path.exists():
        raise FileNotFoundError(f"MoRTH state accidents CSV missing: {accidents_csv_path}")
    df = pd.read_csv(accidents_csv_path)
    fat_map: Dict[str, int] = {}
    if fatalities_csv_path and fatalities_csv_path.exists():
        fdf = pd.read_csv(fatalities_csv_path)
        for _, fr in fdf.iterrows():
            st = str(fr.get("State") or "").strip()
            if st and pd.notna(fr.get("2024 Killed")):
                fat_map[st.lower()] = int(fr["2024 Killed"])

    items: List[AccidentRecordInput] = []
    for _, r in df.iterrows():
        state = str(r["State"]).strip()
        if not state:
            continue
        has_valid_coords = bool(int(r.get("is_valid_coordinates") or 0) == 1) and pd.notna(r.get("latitude")) and pd.notna(r.get("longitude"))
        lat_val = float(r["latitude"]) if has_valid_coords else None
        lon_val = float(r["longitude"]) if has_valid_coords else None
        acc_2024 = int(r["2024 Accidents"]) if pd.notna(r.get("2024 Accidents")) else None
        items.append(
            AccidentRecordInput(
                source_record_key=f"morth_2024_state::{state.lower()}",
                source_dataset="road-accidents-2024-states-road-accidents_geospatial.csv",
                city_or_state=state,
                report_year=2024,
                road_id=None,
                occurred_at_utc=None,
                accidents_count=acc_2024,
                fatalities_count=fat_map.get(state.lower()),
                latitude=lat_val,
                longitude=lon_val,
                attributes={
                    "coordinate_granularity": "state_centroid" if has_valid_coords else "national_or_none",
                    "accidents_2023": int(r["2023 Accidents"]) if pd.notna(r.get("2023 Accidents")) else None,
                    "pct_change_2023_2024": float(r["% change from 2023 to 2024"]) if pd.notna(r.get("% change from 2023 to 2024")) else None,
                },
            )
        )
    return save_accident_records(db, items, on_duplicate="skip")


def query_accident_records(
    db: Session,
    *,
    city_or_state: Optional[str] = None,
    road_id: Optional[str] = None,
    source_dataset: Optional[str] = None,
    min_year: Optional[int] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    stmt = select(AccidentRecord)
    if city_or_state:
        stmt = stmt.where(AccidentRecord.city_or_state.ilike(f"%{city_or_state.strip()}%"))
    if road_id:
        stmt = stmt.where(AccidentRecord.road_id == road_id.strip())
    if source_dataset:
        stmt = stmt.where(AccidentRecord.source_dataset == source_dataset.strip())
    if min_year is not None:
        stmt = stmt.where(AccidentRecord.report_year >= int(min_year))
    stmt = stmt.order_by(AccidentRecord.accident_id.asc()).limit(max(1, int(limit)))
    return [_to_dict(r) for r in db.scalars(stmt).all()]
