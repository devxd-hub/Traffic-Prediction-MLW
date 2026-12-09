"""Anomaly Event Storage Preserving Unsupervised Semantics (Never Confirmed Accidents) (C15)."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models.intelligence import AnomalyEvent, Explanation
from backend.app.services._storage_utils import (
    StorageValidationError,
    finite_float_or_none,
    iso_utc,
    normalize_utc_dt,
    verify_optional_road_exists,
)
from backend.app.services.predictions.service import ensure_model_version


def _to_dict(row: AnomalyEvent) -> Dict[str, Any]:
    return {
        "event_id": row.event_id,
        "schema_version": row.schema_version,
        "dataset_id": row.dataset_id,
        "sensor_id": row.sensor_id,
        "road_id": row.road_id,
        "model_name": row.model_version.model_name if row.model_version else None,
        "model_version": row.model_version.model_version if row.model_version else None,
        "event_timestamp_utc": iso_utc(row.event_timestamp_utc),
        "anomaly_score": row.anomaly_score,
        "detection_threshold": row.detection_threshold,
        "detection_status": row.detection_status,
        "event_category": row.event_category,
        "observed_speed_mph": row.observed_speed_mph,
        "is_confirmed_incident": row.is_confirmed_incident,
        "metadata": row.metadata_json or {},
    }


def save_anomaly_event(
    db: Session,
    event_dict: Mapping[str, Any],
    *,
    on_duplicate: str = "skip",
) -> Dict[str, Any]:
    """Persist Group A AnomalyEvent.to_dict(); strictly blocks CONFIRMED_INCIDENT claims."""
    eid = str(event_dict.get("event_id") or "").strip()
    det_status = str(event_dict.get("detection_status") or "").strip()
    if not eid or not det_status:
        raise StorageValidationError("event_id and detection_status are required.")
    if det_status == "CONFIRMED_INCIDENT" or event_dict.get("event_category") == "CONFIRMED_INCIDENT":
        raise StorageValidationError(
            "Anomaly storage cannot record CONFIRMED_INCIDENT; statistical detectors lack crash labels."
        )

    existing = db.get(AnomalyEvent, eid)
    if existing is not None:
        if on_duplicate == "error":
            raise StorageValidationError(f"Duplicate anomaly event_id '{eid}'.")
        return {"status": "SKIPPED_DUPLICATE", "event": _to_dict(existing)}

    mv = ensure_model_version(
        db,
        model_name=str(event_dict.get("model_name") or ""),
        model_version=str(event_dict.get("model_version") or ""),
        model_family="unsupervised_anomaly",
        task_type="anomaly_detection",
        calibration_status="UNSUPERVISED_STATISTICAL_SCORE",
    )
    road_id = verify_optional_road_exists(db, event_dict.get("road_segment_id") or event_dict.get("road_id"))
    score = finite_float_or_none(event_dict.get("anomaly_score"), "anomaly_score", allow_none=(det_status == "SENSOR_OUTAGE_EXCLUDED"))
    thresh = finite_float_or_none(event_dict.get("detection_threshold"), "detection_threshold", allow_none=False)
    assert thresh is not None
    obs_spd = finite_float_or_none(
        (event_dict.get("traffic_observation") or {}).get("traffic_speed_mph"),
        "observed_speed_mph",
        allow_none=True,
    )

    row = AnomalyEvent(
        event_id=eid,
        schema_version=str(event_dict.get("schema_version") or "A32.1.0"),
        model_version_id=mv.model_version_id,
        road_id=road_id,
        dataset_id=str(event_dict.get("dataset_id") or ""),
        sensor_id=str(event_dict.get("sensor_id") or ""),
        event_timestamp_utc=normalize_utc_dt(event_dict.get("timestamp"), "timestamp"),
        anomaly_score=score,
        detection_threshold=thresh,
        detection_status=det_status,
        event_category=event_dict.get("event_category"),
        observed_speed_mph=obs_spd,
        metadata_json={
            "emitted_at_utc": event_dict.get("emitted_at_utc"),
            "traffic_observation": event_dict.get("traffic_observation"),
            "feature_summary": event_dict.get("feature_summary"),
            "event_metadata": event_dict.get("event_metadata"),
            "warnings": list(event_dict.get("warnings") or ()),
        },
        is_confirmed_incident=False,
    )
    db.add(row)
    db.flush()
    return {"status": "INSERTED", "event": _to_dict(row)}


def query_anomaly_events(
    db: Session,
    *,
    dataset_id: Optional[str] = None,
    sensor_id: Optional[str] = None,
    road_id: Optional[str] = None,
    detection_status: Optional[str] = None,
    start_utc: Optional[Any] = None,
    end_utc: Optional[Any] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    stmt = select(AnomalyEvent)
    if dataset_id:
        stmt = stmt.where(AnomalyEvent.dataset_id == dataset_id.strip())
    if sensor_id:
        stmt = stmt.where(AnomalyEvent.sensor_id == sensor_id.strip())
    if road_id:
        stmt = stmt.where(AnomalyEvent.road_id == road_id.strip())
    if detection_status:
        stmt = stmt.where(AnomalyEvent.detection_status == detection_status.strip())
    if start_utc is not None:
        stmt = stmt.where(AnomalyEvent.event_timestamp_utc >= normalize_utc_dt(start_utc, "start_utc"))
    if end_utc is not None:
        stmt = stmt.where(AnomalyEvent.event_timestamp_utc <= normalize_utc_dt(end_utc, "end_utc"))
    stmt = stmt.order_by(AnomalyEvent.event_timestamp_utc.desc()).limit(max(1, int(limit)))

    rows = db.scalars(stmt).all()
    out: List[Dict[str, Any]] = []
    for r in rows:
        d = _to_dict(r)
        d["explanation_ids"] = [
            e.explanation_id
            for e in db.scalars(select(Explanation).where(Explanation.anomaly_event_id == r.event_id)).all()
        ]
        out.append(d)
    return out
