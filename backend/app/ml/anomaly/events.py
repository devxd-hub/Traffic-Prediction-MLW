"""Standardized anomaly event representation and backend output builder (A32).

Transforms validated traffic observations and A30 detector scores into structured,
timezone-normalized, HTTP-independent event objects ready for backend services,
APIs, frontend charts, and Group B AI orchestration without duplicating inference
logic or fabricating missing road identifiers.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import uuid

import numpy as np
import pandas as pd

from .features import ANOMALY_FEATURE_NAMES
from .models import (
    DEFAULT_ANOMALY_MODELS_DIR,
    load_anomaly_model_bundle,
    score_observations_with_model,
)
from .schemas import EventCategory, ObservationStatus

logger = logging.getLogger("roadguard.anomaly.events")

ANOMALY_SCHEMA_VERSION = "A32.1.0"
VALID_DETECTION_STATUSES: Tuple[str, ...] = tuple(s.value for s in ObservationStatus)


class AnomalyEventValidationError(ValueError):
    """Raised when anomaly event inputs, timestamps, scores, or statuses are invalid."""


def normalize_utc_timestamp(value: Any, field_name: str = "timestamp") -> str:
    """Validate timestamp input and normalize strictly to UTC ISO-8601 (+00:00)."""
    if value is None or isinstance(value, bool):
        raise AnomalyEventValidationError(f"Missing or invalid {field_name}: {value!r}.")
    if isinstance(value, str) and not value.strip():
        raise AnomalyEventValidationError(f"Empty {field_name} string is not allowed.")
    try:
        ts = pd.Timestamp(value)
    except Exception as exc:
        raise AnomalyEventValidationError(
            f"Unparseable {field_name} '{value}': {exc}"
        ) from exc
    if pd.isna(ts):
        raise AnomalyEventValidationError(f"{field_name} resolved to NaT.")
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.isoformat()


def _validate_finite_float(
    value: Any, field_name: str, allow_none: bool = False, min_val: Optional[float] = None
) -> Optional[float]:
    if value is None:
        if allow_none:
            return None
        raise AnomalyEventValidationError(f"Required numeric field '{field_name}' cannot be None.")
    if isinstance(value, bool):
        raise AnomalyEventValidationError(f"Field '{field_name}' must be float, not bool.")
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise AnomalyEventValidationError(
            f"Invalid numeric value for '{field_name}': {value!r}."
        ) from exc
    if not np.isfinite(fval):
        raise AnomalyEventValidationError(
            f"Field '{field_name}' must be finite, got {value!r}."
        )
    if min_val is not None and fval < min_val:
        raise AnomalyEventValidationError(
            f"Field '{field_name}'={fval} must be >= {min_val}."
        )
    return fval


def classify_detection_status(
    anomaly_score: Optional[float],
    detection_threshold: float,
    observed_speed_mph: Optional[float],
    consecutive_anomalous_steps: int = 1,
    persistence_steps: int = 3,
    zero_is_outage: bool = True,
) -> Tuple[ObservationStatus, Optional[EventCategory]]:
    """Deterministically map score, outage state, and streak into status + category."""
    if observed_speed_mph is None or (zero_is_outage and observed_speed_mph <= 0.0):
        return ObservationStatus.SENSOR_OUTAGE_EXCLUDED, None
    score = _validate_finite_float(anomaly_score, "anomaly_score", allow_none=False, min_val=0.0)
    assert score is not None
    if score < detection_threshold:
        return ObservationStatus.NORMAL, None
    if consecutive_anomalous_steps >= persistence_steps:
        return ObservationStatus.POSSIBLE_TRAFFIC_DISRUPTION, EventCategory.TRAFFIC_DISRUPTION
    return ObservationStatus.STATISTICAL_ANOMALY, EventCategory.STATISTICAL_ANOMALY


@dataclass(frozen=True)
class AnomalyEvent:
    """Standardized backend-compatible anomaly event schema (A32)."""

    event_id: str
    schema_version: str
    dataset_id: str
    road_segment_id: Optional[str]
    sensor_id: str
    timestamp: str
    emitted_at_utc: str
    anomaly_score: Optional[float]
    detection_status: str
    event_category: Optional[str]
    traffic_observation: Dict[str, Any]
    model_name: str
    model_version: str
    detection_threshold: float
    feature_summary: Dict[str, float] = field(default_factory=dict)
    event_metadata: Dict[str, Any] = field(default_factory=dict)
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        for req_str in ("event_id", "dataset_id", "sensor_id", "model_name", "model_version"):
            val = getattr(self, req_str)
            if not isinstance(val, str) or not val.strip():
                raise AnomalyEventValidationError(f"'{req_str}' must be a non-empty string.")
        if self.detection_status == EventCategory.CONFIRMED_INCIDENT.value:
            raise AnomalyEventValidationError(
                "Statistical detectors cannot assign detection_status='CONFIRMED_INCIDENT' automatically."
            )
        if self.detection_status not in VALID_DETECTION_STATUSES:
            raise AnomalyEventValidationError(
                f"Invalid detection_status '{self.detection_status}'; expected one of {VALID_DETECTION_STATUSES}."
            )
        _validate_finite_float(self.detection_threshold, "detection_threshold", min_val=1e-9)
        if self.detection_status == ObservationStatus.SENSOR_OUTAGE_EXCLUDED.value:
            if self.anomaly_score is not None or self.event_category is not None:
                raise AnomalyEventValidationError(
                    "SENSOR_OUTAGE_EXCLUDED events must have anomaly_score=None and event_category=None."
                )
        else:
            _validate_finite_float(self.anomaly_score, "anomaly_score", allow_none=False, min_val=0.0)
            if self.detection_status == ObservationStatus.NORMAL.value and self.event_category is not None:
                raise AnomalyEventValidationError("NORMAL events must have event_category=None.")

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["warnings"] = list(self.warnings)
        return payload


def build_anomaly_event(
    *,
    dataset_id: str,
    sensor_id: str,
    timestamp: Any,
    anomaly_score: Optional[float],
    detection_threshold: float,
    model_name: str,
    model_version: str,
    observed_speed_mph: Optional[float],
    expected_baseline_speed_mph: Optional[float] = None,
    clean_speed_change_mph: Optional[float] = None,
    consecutive_anomalous_steps: int = 1,
    persistence_steps: int = 3,
    detection_status: Optional[Union[ObservationStatus, str]] = None,
    road_segment_id: Optional[str] = None,
    verified_road_mapping: bool = False,
    feature_values: Optional[Mapping[str, float]] = None,
    threshold_method: str = "train_quantile_0.99",
    score_definition: str = "Negated model anomaly score (higher = stronger statistical deviation; NOT accident probability)",
    event_id: Optional[str] = None,
) -> AnomalyEvent:
    """Validate fields and construct a standardized A32 AnomalyEvent."""
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise AnomalyEventValidationError("dataset_id must be a non-empty string.")
    if not isinstance(sensor_id, str) or not sensor_id.strip():
        raise AnomalyEventValidationError("sensor_id must be a non-empty string.")

    if road_segment_id is not None and not verified_road_mapping:
        raise AnomalyEventValidationError(
            "road_segment_id cannot be populated without verified_road_mapping=True."
        )

    norm_ts = normalize_utc_timestamp(timestamp, field_name="timestamp")
    emitted_ts = datetime.now(timezone.utc).isoformat()
    thresh_val = _validate_finite_float(detection_threshold, "detection_threshold", min_val=1e-9)
    assert thresh_val is not None
    obs_speed = _validate_finite_float(observed_speed_mph, "observed_speed_mph", allow_none=True, min_val=0.0)
    exp_speed = _validate_finite_float(expected_baseline_speed_mph, "expected_baseline_speed_mph", allow_none=True, min_val=0.0)
    chg_speed = _validate_finite_float(clean_speed_change_mph, "clean_speed_change_mph", allow_none=True)

    is_outage = obs_speed is None or obs_speed <= 0.0
    score_val = _validate_finite_float(anomaly_score, "anomaly_score", allow_none=is_outage, min_val=0.0)

    if detection_status is not None:
        status_str = (
            detection_status.value
            if isinstance(detection_status, ObservationStatus)
            else str(detection_status)
        )
        if status_str == EventCategory.CONFIRMED_INCIDENT.value:
            raise AnomalyEventValidationError(
                "Automated anomaly output cannot assign CONFIRMED_INCIDENT."
            )
        if status_str not in VALID_DETECTION_STATUSES:
            raise AnomalyEventValidationError(
                f"Unsupported detection_status '{status_str}'. Allowed: {VALID_DETECTION_STATUSES}."
            )
        status_enum = ObservationStatus(status_str)
        if status_enum == ObservationStatus.NORMAL:
            cat_enum: Optional[EventCategory] = None
        elif status_enum == ObservationStatus.STATISTICAL_ANOMALY:
            cat_enum = EventCategory.STATISTICAL_ANOMALY
        elif status_enum == ObservationStatus.POSSIBLE_TRAFFIC_DISRUPTION:
            cat_enum = EventCategory.TRAFFIC_DISRUPTION
        else:
            cat_enum = None
            score_val = None
    else:
        status_enum, cat_enum = classify_detection_status(
            anomaly_score=score_val,
            detection_threshold=thresh_val,
            observed_speed_mph=obs_speed,
            consecutive_anomalous_steps=consecutive_anomalous_steps,
            persistence_steps=persistence_steps,
        )
        if status_enum == ObservationStatus.SENSOR_OUTAGE_EXCLUDED:
            score_val = None

    feat_summary: Dict[str, float] = {}
    if feature_values is not None:
        for k, v in feature_values.items():
            fval = _validate_finite_float(v, f"feature_values[{k}]", allow_none=False)
            assert fval is not None
            feat_summary[str(k)] = round(fval, 6)

    warnings: List[str] = [
        "anomaly_score is an uncalibrated unsupervised deviation score (NOT accident probability)."
    ]
    if road_segment_id is None:
        warnings.append(
            "road_segment_id unavailable (0/532 sensors geocoded); retained verified sensor_id only."
        )
    if is_outage:
        warnings.append("Zero or missing speed treated as sensor telemetry outage (not scored as traffic slowdown).")
    if model_name == "isolation_forest":
        warnings.append(
            "Isolation Forest scores may decay on flat depressed-speed plateaus after initial shock onset."
        )

    return AnomalyEvent(
        event_id=event_id or str(uuid.uuid4()),
        schema_version=ANOMALY_SCHEMA_VERSION,
        dataset_id=dataset_id.strip(),
        road_segment_id=road_segment_id.strip() if road_segment_id else None,
        sensor_id=sensor_id.strip(),
        timestamp=norm_ts,
        emitted_at_utc=emitted_ts,
        anomaly_score=round(score_val, 6) if score_val is not None else None,
        detection_status=status_enum.value,
        event_category=cat_enum.value if cat_enum is not None else None,
        traffic_observation={
            "traffic_speed_mph": round(obs_speed, 4) if obs_speed is not None else None,
            "speed_unit": "mph",
            "expected_baseline_speed_mph": round(exp_speed, 4) if exp_speed is not None else None,
            "clean_speed_change_mph": round(chg_speed, 4) if chg_speed is not None else None,
            "is_sensor_outage": is_outage,
        },
        model_name=model_name.strip(),
        model_version=model_version.strip(),
        detection_threshold=round(thresh_val, 6),
        feature_summary=feat_summary,
        event_metadata={
            "consecutive_anomalous_steps": int(consecutive_anomalous_steps),
            "persistence_required_steps": int(persistence_steps),
            "threshold_method": threshold_method,
            "score_interpretation": score_definition,
            "detection_confidence": None,
            "confidence_note": "No labeled incident ground truth exists on METR-LA/PEMS-BAY.",
        },
        warnings=tuple(warnings),
    )


class AnomalyEventService:
    """Backend-ready anomaly scorer & event formatter reusing saved A30 bundles."""

    def __init__(
        self,
        dataset_id: str,
        model_id: str = "isolation_forest",
        models_dir: Path = DEFAULT_ANOMALY_MODELS_DIR,
        persistence_steps: int = 3,
    ) -> None:
        self.dataset_id = dataset_id
        self.model_id = model_id
        self.models_dir = Path(models_dir)
        self.persistence_steps = int(persistence_steps)
        self._bundle: Optional[Dict[str, Any]] = None

    def load(self, force_reload: bool = False) -> Dict[str, Any]:
        if force_reload or self._bundle is None:
            self._bundle = load_anomaly_model_bundle(
                self.dataset_id, self.model_id, models_dir=self.models_dir
            )
        return self._bundle

    def score_and_format_events(
        self,
        *,
        feature_matrix: Optional[np.ndarray],
        sensor_ids: Sequence[str],
        timestamps: Sequence[Any],
        observed_speeds_mph: Sequence[Optional[float]],
        expected_baseline_speeds_mph: Optional[Sequence[Optional[float]]] = None,
        clean_speed_changes_mph: Optional[Sequence[Optional[float]]] = None,
        consecutive_steps: Optional[Sequence[int]] = None,
    ) -> List[AnomalyEvent]:
        """Score valid observations using A30 model bundle and return standardized events."""
        n = len(sensor_ids)
        if not (len(timestamps) == n and len(observed_speeds_mph) == n):
            raise AnomalyEventValidationError(
                "sensor_ids, timestamps, and observed_speeds_mph must have identical length."
            )
        if n == 0:
            raise AnomalyEventValidationError("Input sequence batch cannot be empty.")

        bundle = self.load()
        t_cfg = bundle["threshold_config"]
        threshold = float(t_cfg["threshold_value"])
        model_ver = f"A30.1.0-{self.model_id}"

        outage_flags = [s is None or float(s) <= 0.0 for s in observed_speeds_mph]
        valid_indices = [i for i, is_out in enumerate(outage_flags) if not is_out]

        scores_all: List[Optional[float]] = [None] * n
        if valid_indices:
            if feature_matrix is None or feature_matrix.shape != (n, len(ANOMALY_FEATURE_NAMES)):
                raise AnomalyEventValidationError(
                    f"feature_matrix must have shape ({n}, {len(ANOMALY_FEATURE_NAMES)}) when valid observations exist."
                )
            x_valid = np.asarray(feature_matrix[valid_indices], dtype=np.float32)
            scored = score_observations_with_model(
                self.model_id, bundle["estimator"], x_valid
            )
            for pos, sc_val in zip(valid_indices, scored):
                scores_all[pos] = float(sc_val)

        events: List[AnomalyEvent] = []
        for idx in range(n):
            f_dict = (
                {
                    fname: float(feature_matrix[idx, f_i])
                    for f_i, fname in enumerate(ANOMALY_FEATURE_NAMES)
                }
                if (feature_matrix is not None and not outage_flags[idx])
                else None
            )
            events.append(
                build_anomaly_event(
                    dataset_id=self.dataset_id,
                    sensor_id=str(sensor_ids[idx]),
                    timestamp=timestamps[idx],
                    anomaly_score=scores_all[idx],
                    detection_threshold=threshold,
                    model_name=self.model_id,
                    model_version=model_ver,
                    observed_speed_mph=observed_speeds_mph[idx],
                    expected_baseline_speed_mph=(
                        expected_baseline_speeds_mph[idx]
                        if expected_baseline_speeds_mph is not None
                        else None
                    ),
                    clean_speed_change_mph=(
                        clean_speed_changes_mph[idx]
                        if clean_speed_changes_mph is not None
                        else None
                    ),
                    consecutive_anomalous_steps=(
                        int(consecutive_steps[idx]) if consecutive_steps is not None else 1
                    ),
                    persistence_steps=self.persistence_steps,
                    feature_values=f_dict,
                    threshold_method=str(t_cfg.get("threshold_method", "train_p99")),
                    score_definition=str(t_cfg.get("score_definition", "")),
                )
            )
        return events
