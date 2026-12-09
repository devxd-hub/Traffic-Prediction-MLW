"""Model Explanation Persistence Linked Strictly to Predictions & Anomaly Events (C15)."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models.intelligence import AnomalyEvent, Explanation, Prediction
from backend.app.services._storage_utils import (
    StorageValidationError,
    iso_utc,
    verify_optional_road_exists,
)


def _to_dict(row: Explanation) -> Dict[str, Any]:
    return {
        "explanation_id": row.explanation_id,
        "prediction_id": row.prediction_id,
        "anomaly_event_id": row.anomaly_event_id,
        "domain": row.domain,
        "explanation_type": row.explanation_type,
        "model_name": row.model_name,
        "model_version": row.model_version,
        "road_id": row.road_id,
        "sensor_id": row.sensor_id,
        "method": row.method,
        "is_causal": row.is_causal,
        "feature_attributions": row.feature_attributions_json,
        "summary_text": row.summary_text,
        "metadata": row.metadata_json or {},
        "created_at_utc": iso_utc(row.created_at_utc),
    }


def save_explanation(
    db: Session,
    explanation_dict: Mapping[str, Any],
    *,
    prediction_id: Optional[str] = None,
    anomaly_event_id: Optional[str] = None,
    on_duplicate: str = "skip",
) -> Dict[str, Any]:
    """Persist Group A StandardizedExplanation.to_dict() (forcing is_causal=False)."""
    eid = str(explanation_dict.get("explanation_id") or "").strip()
    method = str(explanation_dict.get("method") or explanation_dict.get("explanation_method") or "").strip()
    if not eid or not method:
        raise StorageValidationError("explanation_id and method are required.")

    existing = db.get(Explanation, eid)
    if existing is not None:
        if on_duplicate == "error":
            raise StorageValidationError(f"Duplicate explanation_id '{eid}'.")
        return {"status": "SKIPPED_DUPLICATE", "explanation": _to_dict(existing)}

    if prediction_id is not None and db.get(Prediction, prediction_id) is None:
        raise StorageValidationError(f"Linked prediction_id '{prediction_id}' does not exist.")
    if anomaly_event_id is not None and db.get(AnomalyEvent, anomaly_event_id) is None:
        raise StorageValidationError(f"Linked anomaly_event_id '{anomaly_event_id}' does not exist.")
    if prediction_id is None and anomaly_event_id is None:
        raise StorageValidationError("Explanation must reference either prediction_id or anomaly_event_id.")

    meta = explanation_dict.get("explanation_metadata") or {}
    road_id = verify_optional_road_exists(
        db,
        explanation_dict.get("road_id") or (meta.get("road_id") if isinstance(meta, Mapping) else None),
    )
    contribs = (
        explanation_dict.get("feature_contributions")
        or explanation_dict.get("top_drivers")
        or explanation_dict.get("feature_attributions")
    )
    if contribs is None:
        raise StorageValidationError("Explanation missing feature contributions / attributions.")

    row = Explanation(
        explanation_id=eid,
        prediction_id=prediction_id,
        anomaly_event_id=anomaly_event_id,
        domain=str(explanation_dict.get("domain") or explanation_dict.get("task_domain") or "accident_risk"),
        explanation_type=str(
            explanation_dict.get("explanation_type")
            or explanation_dict.get("explanation_scope")
            or "local"
        ),
        model_name=explanation_dict.get("model_name"),
        model_version=explanation_dict.get("model_version"),
        road_id=road_id,
        sensor_id=explanation_dict.get("sensor_id") or explanation_dict.get("entity_identifier"),
        method=method,
        feature_attributions_json=contribs,
        is_causal=False,
        summary_text=explanation_dict.get("summary") or explanation_dict.get("summary_text"),
        metadata_json={
            "schema_version": explanation_dict.get("schema_version"),
            "dataset_id": explanation_dict.get("dataset_id"),
            "target_variable": explanation_dict.get("target_variable"),
            "contribution_direction_semantics": explanation_dict.get("contribution_direction_semantics"),
            "timestamp": explanation_dict.get("timestamp"),
            "prediction_output_reference": explanation_dict.get("prediction_output_reference"),
            "important_features": explanation_dict.get("important_features"),
            "warnings_and_limitations": list(explanation_dict.get("warnings_and_limitations") or ()),
            "explanation_metadata": meta if isinstance(meta, Mapping) else {},
        },
    )
    db.add(row)
    db.flush()
    return {"status": "INSERTED", "explanation": _to_dict(row)}


def query_explanations(
    db: Session,
    *,
    prediction_id: Optional[str] = None,
    anomaly_event_id: Optional[str] = None,
    sensor_id: Optional[str] = None,
    road_id: Optional[str] = None,
    domain: Optional[str] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    stmt = select(Explanation)
    if prediction_id:
        stmt = stmt.where(Explanation.prediction_id == prediction_id.strip())
    if anomaly_event_id:
        stmt = stmt.where(Explanation.anomaly_event_id == anomaly_event_id.strip())
    if sensor_id:
        stmt = stmt.where(Explanation.sensor_id == sensor_id.strip())
    if road_id:
        stmt = stmt.where(Explanation.road_id == road_id.strip())
    if domain:
        stmt = stmt.where(Explanation.domain == domain.strip())
    stmt = stmt.order_by(Explanation.created_at_utc.desc()).limit(max(1, int(limit)))
    return [_to_dict(r) for r in db.scalars(stmt).all()]
