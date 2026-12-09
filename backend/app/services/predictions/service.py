"""Prediction Persistence Connecting Directly to Group A Forecast & Risk Schemas (C14)."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models.intelligence import Explanation, ModelVersion, Prediction
from backend.app.services._storage_utils import (
    StorageValidationError,
    finite_float_or_none,
    iso_utc,
    normalize_utc_dt,
    verify_optional_road_exists,
)


def ensure_model_version(
    db: Session,
    *,
    model_name: str,
    model_version: str,
    model_family: str,
    task_type: str,
    calibration_status: str = "NOT_CALIBRATED",
    artifact_path: Optional[str] = None,
) -> ModelVersion:
    name = str(model_name or "").strip()
    ver = str(model_version or "").strip()
    if not name or not ver:
        raise StorageValidationError("model_name and model_version must be non-empty.")

    existing = db.scalars(
        select(ModelVersion).where(ModelVersion.model_name == name, ModelVersion.model_version == ver)
    ).first()
    if existing is not None:
        return existing

    mv = ModelVersion(
        model_name=name,
        model_version=ver,
        model_family=model_family,
        task_type=task_type,
        calibration_status=calibration_status,
        artifact_path=artifact_path,
    )
    db.add(mv)
    db.flush()
    return mv


def _pred_to_dict(row: Prediction, mv: Optional[ModelVersion] = None) -> Dict[str, Any]:
    return {
        "prediction_id": row.prediction_id,
        "domain": row.domain,
        "model_name": mv.model_name if mv else None,
        "model_version": mv.model_version if mv else None,
        "road_id": row.road_id,
        "dataset_id": row.dataset_id,
        "sensor_id": row.sensor_id,
        "target_name": row.target_name,
        "prediction_timestamp_utc": iso_utc(row.prediction_timestamp_utc),
        "forecast_timestamp_utc": iso_utc(row.forecast_timestamp_utc),
        "horizon_minutes": row.horizon_minutes,
        "predicted_value": row.predicted_value,
        "predicted_class": row.predicted_class,
        "decision_threshold": row.decision_threshold,
        "target_unit": row.target_unit,
        "risk_category": row.risk_category,
        "calibration_status": row.calibration_status,
        "prediction_status": row.prediction_status,
        "is_hypothetical": row.is_hypothetical,
        "input_payload": row.input_payload_json,
        "output_metadata": row.output_metadata_json or {},
    }


def save_traffic_forecast_prediction(
    db: Session,
    prediction_dict: Mapping[str, Any],
    *,
    input_payload: Optional[Mapping[str, Any]] = None,
    is_hypothetical: bool = False,
    on_duplicate: str = "skip",
) -> Dict[str, Any]:
    """Persist Group A TrafficForecastPrediction.to_dict() without discarding fields."""
    pid = str(prediction_dict.get("prediction_id") or "").strip()
    if not pid:
        raise StorageValidationError("prediction_id is required.")

    existing = db.get(Prediction, pid)
    if existing is not None:
        if on_duplicate == "error":
            raise StorageValidationError(f"Duplicate prediction_id '{pid}'.")
        return {"status": "SKIPPED_DUPLICATE", "prediction": _pred_to_dict(existing, existing.model_version)}

    mv = ensure_model_version(
        db,
        model_name=str(prediction_dict.get("model_name") or ""),
        model_version=str(prediction_dict.get("model_version") or ""),
        model_family="gradient_boosting" if "xgb" in str(prediction_dict.get("model_name", "")).lower() else "forecasting",
        task_type="traffic_forecasting",
        calibration_status="N/A",
    )
    road_id = verify_optional_road_exists(db, prediction_dict.get("road_id"))
    val = finite_float_or_none(prediction_dict.get("predicted_value"), "predicted_value", allow_none=False)
    assert val is not None

    row = Prediction(
        prediction_id=pid,
        model_version_id=mv.model_version_id,
        road_id=road_id,
        dataset_id=prediction_dict.get("dataset_id"),
        sensor_id=prediction_dict.get("sensor_id"),
        domain="traffic_forecasting",
        target_name=str(prediction_dict.get("target_name") or "traffic_speed"),
        prediction_timestamp_utc=normalize_utc_dt(prediction_dict.get("prediction_timestamp"), "prediction_timestamp"),
        forecast_timestamp_utc=(
            normalize_utc_dt(prediction_dict["forecast_timestamp"], "forecast_timestamp")
            if prediction_dict.get("forecast_timestamp")
            else None
        ),
        horizon_minutes=int(prediction_dict["forecast_horizon_minutes"]) if prediction_dict.get("forecast_horizon_minutes") is not None else None,
        predicted_value=val,
        target_unit=str(prediction_dict.get("target_unit") or "mph"),
        calibration_status="N/A",
        prediction_status=str(prediction_dict.get("prediction_status") or "OK"),
        is_hypothetical=bool(is_hypothetical),
        input_payload_json=dict(input_payload) if input_payload else None,
        output_metadata_json={"input_timestamp": prediction_dict.get("input_timestamp")},
    )
    db.add(row)
    db.flush()
    return {"status": "INSERTED", "prediction": _pred_to_dict(row, mv)}


def save_accident_risk_prediction(
    db: Session,
    prediction_dict: Mapping[str, Any],
    *,
    input_payload: Optional[Mapping[str, Any]] = None,
    road_id: Optional[str] = None,
    is_hypothetical: bool = True,
    on_duplicate: str = "skip",
) -> Dict[str, Any]:
    """Persist Group A AccidentRiskPrediction.to_dict() distinguishing NOT_CALIBRATED risk propensity."""
    pid = str(prediction_dict.get("prediction_id") or "").strip()
    if not pid:
        raise StorageValidationError("prediction_id is required.")

    existing = db.get(Prediction, pid)
    if existing is not None:
        if on_duplicate == "error":
            raise StorageValidationError(f"Duplicate prediction_id '{pid}'.")
        return {"status": "SKIPPED_DUPLICATE", "prediction": _pred_to_dict(existing, existing.model_version)}

    cal_status = str(prediction_dict.get("calibration_status") or "NOT_CALIBRATED")
    mv = ensure_model_version(
        db,
        model_name=str(prediction_dict.get("model_name") or ""),
        model_version=str(prediction_dict.get("model_version") or ""),
        model_family="tabular_risk_classifier",
        task_type="accident_risk",
        calibration_status=cal_status,
    )
    resolved_road_id = verify_optional_road_exists(
        db,
        road_id if road_id is not None else prediction_dict.get("road_id") or prediction_dict.get("road_or_geographical_identifier"),
    )
    val = finite_float_or_none(prediction_dict.get("relative_risk_score"), "relative_risk_score", allow_none=False)
    assert val is not None
    thresh = finite_float_or_none(prediction_dict.get("decision_threshold"), "decision_threshold", allow_none=True)

    row = Prediction(
        prediction_id=pid,
        model_version_id=mv.model_version_id,
        road_id=resolved_road_id,
        dataset_id="kaggle_accident_risk",
        sensor_id=None,
        domain="accident_risk",
        target_name="accident_risk_relative_score",
        prediction_timestamp_utc=normalize_utc_dt(prediction_dict.get("prediction_timestamp"), "prediction_timestamp"),
        predicted_value=val,
        predicted_class=int(prediction_dict["predicted_class"]) if prediction_dict.get("predicted_class") is not None else None,
        decision_threshold=thresh,
        target_unit="uncalibrated_score_0_to_1",
        risk_category=prediction_dict.get("risk_category"),
        calibration_status=cal_status,
        prediction_status="OK",
        is_hypothetical=bool(is_hypothetical),
        input_payload_json=dict(input_payload) if input_payload else None,
        output_metadata_json={
            "target_definition": prediction_dict.get("target_definition"),
            "prediction_horizon": prediction_dict.get("prediction_horizon"),
            "road_or_geographical_identifier": prediction_dict.get("road_or_geographical_identifier"),
            "warnings": list(prediction_dict.get("warnings") or ()),
        },
    )
    db.add(row)
    db.flush()
    return {"status": "INSERTED", "prediction": _pred_to_dict(row, mv)}


def query_predictions(
    db: Session,
    *,
    domain: Optional[str] = None,
    sensor_id: Optional[str] = None,
    road_id: Optional[str] = None,
    start_utc: Optional[Any] = None,
    end_utc: Optional[Any] = None,
    include_hypothetical: bool = True,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    stmt = select(Prediction)
    if domain:
        stmt = stmt.where(Prediction.domain == domain.strip())
    if sensor_id:
        stmt = stmt.where(Prediction.sensor_id == sensor_id.strip())
    if road_id:
        stmt = stmt.where(Prediction.road_id == road_id.strip())
    if not include_hypothetical:
        stmt = stmt.where(Prediction.is_hypothetical.is_(False))
    if start_utc is not None:
        stmt = stmt.where(Prediction.prediction_timestamp_utc >= normalize_utc_dt(start_utc, "start_utc"))
    if end_utc is not None:
        stmt = stmt.where(Prediction.prediction_timestamp_utc <= normalize_utc_dt(end_utc, "end_utc"))
    stmt = stmt.order_by(Prediction.prediction_timestamp_utc.desc()).limit(max(1, int(limit)))
    return [_pred_to_dict(r, r.model_version) for r in db.scalars(stmt).all()]


def get_prediction_with_explanations(db: Session, prediction_id: str) -> Optional[Dict[str, Any]]:
    row = db.get(Prediction, prediction_id.strip())
    if row is None:
        return None
    exps = db.scalars(select(Explanation).where(Explanation.prediction_id == row.prediction_id)).all()
    out = _pred_to_dict(row, row.model_version)
    out["explanations"] = [
        {
            "explanation_id": e.explanation_id,
            "method": e.method,
            "is_causal": e.is_causal,
            "feature_attributions": e.feature_attributions_json,
            "summary_text": e.summary_text,
            "metadata": e.metadata_json or {},
            "created_at_utc": iso_utc(e.created_at_utc),
        }
        for e in exps
    ]
    return out
