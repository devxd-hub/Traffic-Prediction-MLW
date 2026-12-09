"""Risk Prediction (C18), Geographic Hotspots (C19), Explanations (C20) & Anomaly APIs (C21)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Query, Request, status
import numpy as np
import pandas as pd
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.app.api.v1.deps import get_request_db, require_api_key
from backend.app.core.config import PROJECT_ROOT
from backend.app.core.exceptions import RoadguardAPIError, ServiceUnavailableError
from backend.app.explainability import RoadguardExplainer, standardize_explanation
from backend.app.intelligence.orchestrator.pipeline import _run_anomaly_detection_and_explanation
from backend.app.llm.tools import execute_validated_tool
from backend.app.ml.accident_risk.inference import (
    REQUIRED_RAW_INPUT_FIELDS,
    AccidentRiskRequest,
    RiskValidationError,
)
from backend.app.schemas.common import APIResponse
from backend.app.schemas.risk import (
    AccidentRiskFeatureInput,
    AnomalyDetectData,
    AnomalyDetectRequest,
    AnomalyEventsListData,
    AnomalyEventsQuery,
    GeoRoadRiskHotspot,
    RiskDatasetSample,
    RiskExplanationData,
    RiskHotspotsData,
    RiskHotspotsQuery,
    RiskPredictionData,
    RiskSamplesData,
)
from backend.app.services._storage_utils import StorageValidationError
from backend.app.services.accidents import query_accident_records
from backend.app.services.anomalies import query_anomaly_events, save_anomaly_event
from backend.app.services.explanations import save_explanation
from backend.app.services.geo.spatial import (
    InvalidCoordinateError,
    find_accidents_in_bbox,
    find_nearby_accidents,
    find_nearby_road_segments,
    find_roads_in_bbox,
)
from backend.app.services.predictions import query_predictions, save_accident_risk_prediction
from training.ml_runner import _build_risk_engine

from ._helpers import handle_storage_exception, ok_envelope

router = APIRouter(
    tags=["Risk, Hotspots, Explainability & Anomalies (C18–C21)"],
    dependencies=[Depends(require_api_key)],
)


def _risk_mapping_from_payload(payload: AccidentRiskFeatureInput) -> Dict[str, Any]:
    return payload.model_dump(exclude={"model_id", "allow_missing_feature_values", "persist"})


def _validate_risk_request(payload: AccidentRiskFeatureInput) -> AccidentRiskRequest:
    try:
        return AccidentRiskRequest.from_mapping(_risk_mapping_from_payload(payload))
    except RiskValidationError as exc:
        raise RoadguardAPIError(
            code="INVALID_RISK_INPUT",
            message=str(exc),
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        ) from exc


@router.post(
    "/risk/predict",
    response_model=APIResponse[RiskPredictionData],
    summary="C18: Scenario-Based Relative Accident-Risk Scoring",
)
def predict_accident_risk(
    payload: AccidentRiskFeatureInput,
    request: Request,
    db: Session = Depends(get_request_db),
) -> APIResponse[RiskPredictionData]:
    """Run Group A A28 relative accident-risk inference (explicitly uncalibrated & hypothetical)."""
    raw_map = _risk_mapping_from_payload(payload)
    if not payload.allow_missing_feature_values:
        # Delegate directly to registered Group A tool when strict 12-feature contract applies
        res = execute_validated_tool("get_accident_risk", {"model_id": payload.model_id, **raw_map})
        if res.get("status") != "OK":
            raise RoadguardAPIError(
                code="INVALID_RISK_INPUT",
                message=str(res.get("error") or res.get("reason") or "Risk inference failed."),
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            )
        pred_dict = dict(res["data"])
    else:
        try:
            engine = _build_risk_engine(payload.model_id, None)
            req = _validate_risk_request(payload)
            pred_dict = engine.predict(req, allow_missing_feature_values=True).to_dict()
        except RiskValidationError as exc:
            raise RoadguardAPIError(
                code="INVALID_RISK_INPUT",
                message=str(exc),
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            ) from exc
        except FileNotFoundError as exc:
            raise ServiceUnavailableError("accident_risk_model", str(exc)) from exc

    persisted = False
    if payload.persist:
        try:
            save_accident_risk_prediction(
                db,
                pred_dict,
                input_payload={"model_id": payload.model_id, **raw_map},
                is_hypothetical=True,
            )
            db.commit()
            persisted = True
        except (StorageValidationError, SQLAlchemyError) as exc:
            db.rollback()
            handle_storage_exception(exc)

    return ok_envelope(
        request,
        RiskPredictionData(
            **pred_dict,
            is_hypothetical=True,
            persisted=persisted,
        ),
        message=f"Computed relative risk category '{pred_dict.get('risk_category')}' (NOT_CALIBRATED hypothetical scenario).",
    )


@router.get(
    "/risk/hotspots",
    response_model=APIResponse[RiskHotspotsData],
    summary="C19: Geographic Road Risk Hotspots & Recorded Crash Separation",
)
def get_risk_hotspots(
    request: Request,
    min_lat: Optional[float] = Query(default=None),
    min_lon: Optional[float] = Query(default=None),
    max_lat: Optional[float] = Query(default=None),
    max_lon: Optional[float] = Query(default=None),
    latitude: Optional[float] = Query(default=None),
    longitude: Optional[float] = Query(default=None),
    radius_m: float = Query(default=5000.0),
    highway_class: Optional[str] = Query(default=None),
    include_city_aggregates: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_request_db),
) -> APIResponse[RiskHotspotsData]:
    """Return WGS84 road-segment hotspots distinguishing model predictions from historical accidents."""
    try:
        q = RiskHotspotsQuery(
            min_lat=min_lat,
            min_lon=min_lon,
            max_lat=max_lat,
            max_lon=max_lon,
            latitude=latitude,
            longitude=longitude,
            radius_m=radius_m,
            highway_class=highway_class,
            include_city_aggregates=include_city_aggregates,
            limit=limit,
        )
    except ValidationError as exc:
        raise RoadguardAPIError(
            code="VALIDATION_ERROR",
            message=f"Invalid geospatial hotspot query: {exc}",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        ) from exc

    query_mode = "bbox" if q.min_lat is not None else "radius"
    try:
        if query_mode == "bbox":
            roads = find_roads_in_bbox(
                db,
                min_lat=float(q.min_lat),
                min_lon=float(q.min_lon),
                max_lat=float(q.max_lat),
                max_lon=float(q.max_lon),
                highway_class=q.highway_class,
                limit=q.limit,
            )
            nearby_acc = find_accidents_in_bbox(
                db,
                min_lat=float(q.min_lat),
                min_lon=float(q.min_lon),
                max_lat=float(q.max_lat),
                max_lon=float(q.max_lon),
                limit=q.limit,
            )
        else:
            roads = find_nearby_road_segments(
                db,
                latitude=float(q.latitude),
                longitude=float(q.longitude),
                radius_m=float(q.radius_m),
                highway_class=q.highway_class,
                limit=q.limit,
            )
            nearby_acc = find_nearby_accidents(
                db,
                latitude=float(q.latitude),
                longitude=float(q.longitude),
                radius_m=float(q.radius_m),
                limit=q.limit,
            )

        hotspots: List[GeoRoadRiskHotspot] = []
        for seg in roads:
            preds = query_predictions(db, domain="accident_risk", road_id=seg.road_id, limit=1)
            acc_rows = query_accident_records(db, road_id=seg.road_id, limit=50)
            pred_payload = preds[0] if preds else None
            acc_summary = (
                {
                    "records_count": len(acc_rows),
                    "total_accidents_reported": sum(int(r.get("accidents_count") or 0) for r in acc_rows),
                    "total_fatalities_reported": sum(int(r.get("fatalities_count") or 0) for r in acc_rows),
                    "source_datasets": sorted({str(r["source_dataset"]) for r in acc_rows}),
                }
                if acc_rows
                else None
            )
            hotspots.append(
                GeoRoadRiskHotspot(
                    road_id=seg.road_id,
                    road_name=seg.road_name,
                    highway_class=seg.highway_class,
                    region_name=seg.region_name,
                    srid=4326,
                    centroid_lat=seg.centroid_lat,
                    centroid_lon=seg.centroid_lon,
                    distance_m=seg.distance_m,
                    predicted_risk=pred_payload,
                    historical_accident_summary=acc_summary,
                    is_predicted_risk_only=bool(pred_payload is not None and acc_summary is None),
                    is_confirmed_accident_location=bool(acc_summary is not None),
                )
            )

        city_agg: List[Dict[str, Any]] = []
        if q.include_city_aggregates:
            city_agg = query_accident_records(
                db,
                source_dataset="indian_city_annual_risk_profile.csv",
                limit=q.limit,
            )
    except InvalidCoordinateError as exc:
        raise RoadguardAPIError(
            code="INVALID_COORDINATES",
            message=str(exc),
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        ) from exc
    except SQLAlchemyError as exc:
        raise ServiceUnavailableError(
            "database",
            "Geospatial road/prediction tables unavailable or database connection failed.",
        ) from exc

    notes = [
        "All spatial outputs use WGS84 (SRID 4326).",
        "Predicted model risk ('predicted_risk') is strictly separated from verified historical accident counts ('historical_accident_summary' / 'nearby_recorded_accidents').",
    ]
    if not hotspots:
        notes.append(
            "No geocoded road segments exist within the requested spatial region (0/532 METR-LA/PEMS-BAY sensors carry coordinates)."
        )
    if nearby_acc:
        notes.append(
            "Recorded accident markers represent MoRTH 2024 city/state centroids (road_id=null), strictly separate from road segments."
        )

    return ok_envelope(
        request,
        RiskHotspotsData(
            srid=4326,
            query_mode=query_mode,
            total_road_hotspots=len(hotspots),
            hotspots=hotspots,
            nearby_recorded_accidents=nearby_acc,
            unmapped_city_aggregates=city_agg,
            coverage_notes=notes,
        ),
        message=f"Returned {len(hotspots)} road segment(s) in SRID 4326 {query_mode} query.",
    )


@router.post(
    "/risk/explain",
    response_model=APIResponse[RiskExplanationData],
    summary="C20: Local Non-Causal SHAP Explanation for Accident Risk",
)
def explain_accident_risk(
    payload: AccidentRiskFeatureInput,
    request: Request,
    db: Session = Depends(get_request_db),
) -> APIResponse[RiskExplanationData]:
    """Run Group A A33/A36 RoadguardExplainer + standardized non-causal SHAP attributions."""
    req = _validate_risk_request(payload)
    try:
        explainer = RoadguardExplainer()
        pred_obj, local_exp = explainer.explain_risk_local(
            req,
            model_id=payload.model_id,
            allow_missing_feature_values=payload.allow_missing_feature_values,
            top_k=5,
        )
        std = standardize_explanation(local_exp, top_k=5, prediction_reference=pred_obj.to_dict())
    except RiskValidationError as exc:
        raise RoadguardAPIError(
            code="INVALID_RISK_INPUT",
            message=str(exc),
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        ) from exc
    except FileNotFoundError as exc:
        raise ServiceUnavailableError("explainability_model", str(exc)) from exc

    pred_dict = pred_obj.to_dict()
    std_dict = std.to_dict()
    rag_summary = std.to_rag_summary()

    persisted = False
    if payload.persist:
        try:
            save_accident_risk_prediction(
                db,
                pred_dict,
                input_payload=_risk_mapping_from_payload(payload),
                is_hypothetical=True,
            )
            save_explanation(db, std_dict, prediction_id=pred_obj.prediction_id)
            db.commit()
            persisted = True
        except (StorageValidationError, SQLAlchemyError) as exc:
            db.rollback()
            handle_storage_exception(exc)

    return ok_envelope(
        request,
        RiskExplanationData(
            prediction=pred_dict,
            explanation=rag_summary,
            is_causal=False,
            persisted=persisted,
        ),
        message="Generated standardized non-causal SHAP explanation for scenario risk.",
    )


@router.post(
    "/anomalies/detect",
    response_model=APIResponse[AnomalyDetectData],
    summary="C21: Unsupervised Traffic Anomaly Detection & Explanation",
)
def detect_traffic_anomaly(
    payload: AnomalyDetectRequest,
    request: Request,
    db: Session = Depends(get_request_db),
) -> APIResponse[AnomalyDetectData]:
    """Run Group A IsolationForest anomaly scoring (never confirmed incidents; outage-aware)."""
    obs_list = (
        [step.model_dump() for step in payload.observations]
        if payload.observations is not None
        else None
    )
    try:
        res = _run_anomaly_detection_and_explanation(
            dataset_id=payload.dataset_id,
            sensor_id=payload.sensor_id,
            test_index=payload.test_index,
            anomaly_observations=obs_list,
            feature_vector=payload.feature_vector,
        )
    except KeyError as exc:
        raise RoadguardAPIError(
            code="NOT_FOUND",
            message=f"Unknown sensor_id or dataset key: {exc}",
            status_code=status.HTTP_404_NOT_FOUND,
        ) from exc
    except ValueError as exc:
        raise RoadguardAPIError(
            code="INVALID_ANOMALY_INPUT",
            message=str(exc),
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        ) from exc
    except FileNotFoundError as exc:
        raise ServiceUnavailableError("anomaly_model", str(exc)) from exc

    ev_dict = res["event"]
    exp_dict = res.get("explanation") if payload.include_explanation else None

    persisted = False
    if payload.persist:
        try:
            save_anomaly_event(db, ev_dict)
            if exp_dict is not None:
                save_explanation(
                    db,
                    {**exp_dict, "method": exp_dict.get("method") or "TreeSHAP"},
                    anomaly_event_id=ev_dict["event_id"],
                )
            db.commit()
            persisted = True
        except (StorageValidationError, SQLAlchemyError) as exc:
            db.rollback()
            handle_storage_exception(exc)

    return ok_envelope(
        request,
        AnomalyDetectData(
            event=ev_dict,
            explanation=exp_dict,
            is_confirmed_incident=False,
            persisted=persisted,
            error=res.get("error"),
        ),
        message=f"Anomaly scoring complete ({ev_dict.get('detection_status')}; unsupervised score only).",
    )


@router.get(
    "/anomalies/events",
    response_model=APIResponse[AnomalyEventsListData],
    summary="C21: Query Stored Anomaly Events",
)
def list_stored_anomaly_events(
    request: Request,
    dataset_id: Optional[str] = Query(default=None),
    sensor_id: Optional[str] = Query(default=None),
    road_id: Optional[str] = Query(default=None),
    detection_status: Optional[str] = Query(default=None),
    start_utc: Optional[str] = Query(default=None),
    end_utc: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    db: Session = Depends(get_request_db),
) -> APIResponse[AnomalyEventsListData]:
    """Query persisted AnomalyEvent rows from C15 storage."""
    try:
        q = AnomalyEventsQuery(
            dataset_id=dataset_id,
            sensor_id=sensor_id,
            road_id=road_id,
            detection_status=detection_status,
            start_utc=start_utc,
            end_utc=end_utc,
            limit=limit,
        )
    except ValidationError as exc:
        raise RoadguardAPIError(
            code="VALIDATION_ERROR",
            message=f"Invalid anomaly query parameters: {exc}",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        ) from exc

    try:
        rows = query_anomaly_events(
            db,
            dataset_id=q.dataset_id,
            sensor_id=q.sensor_id,
            road_id=q.road_id,
            detection_status=q.detection_status,
            start_utc=q.start_utc,
            end_utc=q.end_utc,
            limit=q.limit,
        )
    except (StorageValidationError, SQLAlchemyError) as exc:
        if isinstance(exc, SQLAlchemyError):
            raise ServiceUnavailableError(
                "database",
                "Anomaly events table unavailable or database connection failed.",
            ) from exc
        handle_storage_exception(exc)

    return ok_envelope(
        request,
        AnomalyEventsListData(count=len(rows), events=rows),
        message=f"Retrieved {len(rows)} anomaly event(s).",
    )


@router.get(
    "/risk/samples",
    response_model=APIResponse[RiskSamplesData],
    summary="Retrieve Real Supplied Accident-Risk Dataset Samples & Latest DB Score",
)
def get_risk_dataset_samples(
    request: Request,
    limit: int = Query(default=10, ge=1, le=50),
    db: Session = Depends(get_request_db),
) -> APIResponse[RiskSamplesData]:
    """Expose genuine complete rows from accident_risk_prepared.csv plus latest persisted prediction."""
    prep_csv = PROJECT_ROOT / "datasets" / "processed" / "accident_risk" / "accident_risk_prepared.csv"
    samples: List[RiskDatasetSample] = []
    if prep_csv.exists():
        df = pd.read_csv(prep_csv)
        complete_mask = df["missing_feature_count"] == 0 if "missing_feature_count" in df.columns else True
        sub = df[(df["split"] == "test") & complete_mask].head(limit)
        for _, row in sub.iterrows():
            feats = {
                col: (
                    float(row[col])
                    if isinstance(row[col], (np.floating, float))
                    else (int(row[col]) if isinstance(row[col], (np.integer, int)) else str(row[col]))
                )
                for col in REQUIRED_RAW_INPUT_FIELDS
            }
            samples.append(
                RiskDatasetSample(
                    record_id=str(row.get("record_id") or f"row_{int(row['original_row_index'])}"),
                    original_row_index=int(row["original_row_index"]),
                    split=str(row["split"]),
                    features=feats,
                )
            )

    latest_pred: Optional[Dict[str, Any]] = None
    try:
        preds = query_predictions(db, domain="accident_risk", limit=1)
        if preds:
            latest_pred = preds[0]
    except SQLAlchemyError:
        latest_pred = None

    return ok_envelope(
        request,
        RiskSamplesData(samples=samples, latest_prediction=latest_pred),
        message=f"Returned {len(samples)} real accident-risk dataset sample(s).",
    )
