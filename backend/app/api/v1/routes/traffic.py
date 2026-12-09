"""Traffic Forecast (C16) & Traffic History (C17) API Endpoints."""

from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, Depends, Query, Request, status
import numpy as np
import pandas as pd
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.app.api.v1.deps import get_request_db, require_api_key
from backend.app.core.config import PROJECT_ROOT
from backend.app.core.exceptions import RoadguardAPIError, ServiceUnavailableError
from backend.app.llm.tools import execute_validated_tool
from backend.app.ml.traffic.forecasting_config import ForecastingConfig
from backend.app.ml.traffic.forecasting_data import load_prepared_splits
from backend.app.schemas.common import APIResponse, SafeIdentifier
from backend.app.schemas.traffic import (
    TrafficForecastData,
    TrafficForecastRequest,
    TrafficHistoryData,
    TrafficHistoryQuery,
    TrafficHistoryRecord,
    TrafficObservationStep,
    TrafficSensorSummary,
    TrafficSensorsListData,
    TrafficWindowData,
)
from backend.app.services._storage_utils import StorageValidationError
from backend.app.services.predictions import save_traffic_forecast_prediction
from backend.app.services.traffic import query_traffic_observations

from ._helpers import handle_storage_exception, ok_envelope, raise_for_tool_failure

router = APIRouter(
    prefix="/traffic",
    tags=["Traffic Intelligence (C16–C17)"],
    dependencies=[Depends(require_api_key)],
)


@router.post(
    "/forecast",
    response_model=APIResponse[TrafficForecastData],
    summary="C16: Short-Term Traffic Speed Forecast",
)
def forecast_traffic_speed(
    payload: TrafficForecastRequest,
    request: Request,
    db: Session = Depends(get_request_db),
) -> APIResponse[TrafficForecastData]:
    """Run Group A short-term traffic speed forecasting (XGBoost) with strict schema checks."""
    tool_args = {
        "dataset_id": payload.dataset_id,
        "model": payload.model,
        "horizon_minutes": payload.horizon_minutes,
        "test_index": payload.test_index,
    }
    if payload.sensor_id is not None:
        tool_args["sensor_id"] = payload.sensor_id
    if payload.historical_observations is not None:
        tool_args["historical_observations"] = [
            step.model_dump() for step in payload.historical_observations
        ]

    res = execute_validated_tool("get_traffic_forecast", tool_args)
    if res.get("status") != "OK":
        raise_for_tool_failure("traffic_forecast", res)

    pred_dict = dict(res["data"])
    persisted = False
    if payload.persist:
        try:
            save_traffic_forecast_prediction(
                db,
                pred_dict,
                input_payload=tool_args,
                is_hypothetical=False,
            )
            db.commit()
            persisted = True
        except (StorageValidationError, SQLAlchemyError) as exc:
            db.rollback()
            handle_storage_exception(exc)

    warnings = list(res.get("warnings") or ()) + list(pred_dict.get("warnings") or ())
    out = TrafficForecastData(
        **{k: v for k, v in pred_dict.items() if k != "warnings"},
        persisted=persisted,
        warnings=list(dict.fromkeys(str(w) for w in warnings if w)),
    )
    return ok_envelope(
        request,
        out,
        message=f"Generated {payload.horizon_minutes}m speed forecast for sensor '{out.sensor_id}'.",
    )


@router.get(
    "/history",
    response_model=APIResponse[TrafficHistoryData],
    summary="C17: Query Stored Historical Traffic Observations",
)
def get_traffic_history(
    request: Request,
    dataset_id: Optional[str] = Query(default=None),
    sensor_id: Optional[str] = Query(default=None),
    road_id: Optional[str] = Query(default=None),
    start_utc: Optional[str] = Query(default=None),
    end_utc: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_request_db),
) -> APIResponse[TrafficHistoryData]:
    """Retrieve stored historical traffic speed telemetry by dataset, sensor, road, and UTC time window."""
    try:
        q = TrafficHistoryQuery(
            dataset_id=dataset_id,
            sensor_id=sensor_id,
            road_id=road_id,
            start_utc=start_utc,
            end_utc=end_utc,
            limit=limit,
        )
    except ValidationError as exc:
        raise RoadguardAPIError(
            code="VALIDATION_ERROR",
            message=f"Invalid traffic history query parameters: {exc}",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        ) from exc

    try:
        rows = query_traffic_observations(
            db,
            dataset_id=q.dataset_id,
            sensor_id=q.sensor_id,
            road_id=q.road_id,
            start_utc=q.start_utc,
            end_utc=q.end_utc,
            limit=q.limit,
        )
    except (StorageValidationError, SQLAlchemyError) as exc:
        if isinstance(exc, SQLAlchemyError):
            raise ServiceUnavailableError(
                "database",
                "Traffic observations table unavailable or database connection failed.",
            ) from exc
        handle_storage_exception(exc)

    records = [TrafficHistoryRecord(**r) for r in rows]
    notes = [
        "Traffic sensor road_id values may be Null where sensors are unmapped (0/532 geocoded in METR-LA/PEMS-BAY)."
    ]
    if not records:
        notes.append("No stored traffic observations matched the supplied filters.")

    return ok_envelope(
        request,
        TrafficHistoryData(
            count=len(records),
            filters={
                "dataset_id": q.dataset_id,
                "sensor_id": q.sensor_id,
                "road_id": q.road_id,
                "start_utc": q.start_utc,
                "end_utc": q.end_utc,
                "limit": q.limit,
            },
            records=records,
            coverage_notes=notes,
        ),
        message=f"Retrieved {len(records)} traffic observation(s).",
    )


@router.get(
    "/sensors",
    response_model=APIResponse[TrafficSensorsListData],
    summary="List Verified METR-LA & PEMS-BAY Traffic Sensors",
)
def list_traffic_sensors(
    request: Request,
    dataset_id: Optional[Literal["metr_la", "pems_bay"]] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=532),
) -> APIResponse[TrafficSensorsListData]:
    """Return real sensor metadata inventory preserving road_id=None (0/532 geocoded)."""
    inv_path = PROJECT_ROOT / "datasets" / "processed" / "harmonized" / "sensor_metadata_inventory.csv"
    if not inv_path.exists():
        raise ServiceUnavailableError("sensor_inventory", f"Missing sensor metadata inventory at '{inv_path}'.")

    df = pd.read_csv(inv_path, dtype={"dataset_id": str, "sensor_id": str})
    if dataset_id:
        df = df[df["dataset_id"] == dataset_id]

    sensors = [
        TrafficSensorSummary(
            dataset_id=str(r["dataset_id"]),
            sensor_id=str(r["sensor_id"]),
            sensor_index=int(r["sensor_index"]),
            observation_count=int(r["observation_count"]),
            zero_reading_pct=round(float(r["zero_reading_pct"]), 3),
            min_speed_mph=round(float(r["min_speed"]), 3) if pd.notna(r.get("min_speed")) else None,
            max_speed_mph=round(float(r["max_speed"]), 3) if pd.notna(r.get("max_speed")) else None,
            mean_speed_nonzero_mph=round(float(r["mean_speed_nonzero"]), 3)
            if pd.notna(r.get("mean_speed_nonzero"))
            else None,
            road_id=None,
            latitude=None,
            longitude=None,
            metadata_status=str(r.get("metadata_status") or "coordinates_unavailable_in_repository"),
        )
        for _, r in df.head(limit).iterrows()
    ]
    return ok_envelope(
        request,
        TrafficSensorsListData(
            count=len(sensors),
            dataset_filter=dataset_id,
            geocoded_count=0,
            sensors=sensors,
        ),
        message=f"Returned {len(sensors)} verified traffic sensor metadata record(s).",
    )


@router.get(
    "/window",
    response_model=APIResponse[TrafficWindowData],
    summary="Extract Genuine 12-Step 5-Min Observation Sequence from Test Split",
)
def get_traffic_observation_window(
    request: Request,
    dataset_id: Literal["metr_la", "pems_bay"] = Query(default="metr_la"),
    sensor_id: Optional[SafeIdentifier] = Query(default=None),
    test_index: int = Query(default=0, ge=0),
) -> APIResponse[TrafficWindowData]:
    """Return a real contiguous 12-step held-out observation sequence (no synthetic fallback)."""
    cfg = ForecastingConfig()
    try:
        panel, splits, _ = load_prepared_splits(dataset_id, cfg)
    except Exception as exc:
        raise ServiceUnavailableError("traffic_splits", f"Unable to load prepared test split for '{dataset_id}': {exc}") from exc

    sid = sensor_id or str(panel.sensor_ids[0])
    if sid not in panel.sensor_ids:
        raise RoadguardAPIError(
            code="NOT_FOUND",
            message=f"Unknown sensor_id '{sid}' for '{dataset_id}'.",
            status_code=status.HTTP_404_NOT_FOUND,
        )
    s_idx = panel.sensor_ids.index(sid)
    warm_start = splits.val_end + (cfg.history_window_steps - 1)
    max_origins = splits.total_timestamps - warm_start
    if test_index >= max_origins:
        raise RoadguardAPIError(
            code="INVALID_INPUT",
            message=f"test_index={test_index} out of bounds [0, {max_origins - 1}].",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )
    origin_idx = warm_start + int(test_index)
    hist_start = origin_idx - cfg.history_window_steps + 1
    speed_mat = panel.data[:, s_idx, panel.speed_index]
    steps = [
        TrafficObservationStep(
            timestamp=pd.Timestamp(panel.timestamps[t]).isoformat(),
            traffic_speed=float(speed_mat[t]) if np.isfinite(speed_mat[t]) else None,
        )
        for t in range(hist_start, origin_idx + 1)
    ]
    return ok_envelope(
        request,
        TrafficWindowData(
            dataset_id=dataset_id,
            sensor_id=sid,
            road_id=None,
            test_index=test_index,
            data_source=f"HELD_OUT_TEST_SPLIT ({dataset_id}_test.npz, test_index={test_index})",
            steps=steps,
        ),
        message=f"Extracted genuine 12-step sequence for sensor '{sid}' ({dataset_id}).",
    )
