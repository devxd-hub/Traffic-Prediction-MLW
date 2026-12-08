"""Reusable traffic forecast inference engine for ROADGUARD backend integration (A23).

Loads the A22-selected XGBoost models and saved preprocessing artifacts once,
validates contracts and feature ordering, applies identical training-time
preprocessing (zero refitting, zero future leakage), and returns structured
prediction objects without depending on training notebooks or FastAPI.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import uuid

import numpy as np
import pandas as pd
import xgboost as xgb

from .forecasting_config import DEFAULT_DATASET_SPECS, DatasetForecastSpec, PROJECT_ROOT
from .xgboost_model import (
    DEFAULT_XGBOOST_MODELS_DIR,
    XGBOOST_FEATURE_NAMES,
    load_xgboost_model,
)

logger = logging.getLogger("roadguard.traffic.inference")

DEFAULT_SENSOR_INVENTORY_CSV = (
    PROJECT_ROOT / "datasets" / "processed" / "harmonized" / "sensor_metadata_inventory.csv"
)

_SCALED_SPEED_FEATURES = {
    "traffic_speed",
    "speed_lag_1",
    "speed_lag_2",
    "speed_lag_3",
    "speed_lag_6",
    "speed_lag_11",
    "speed_rolling_mean",
}

_REQUIRED_SCALER_KEYS = (
    "traffic_speed",
    "speed_rolling_mean",
    "speed_rolling_std",
    "speed_change",
)


class ForecastInferenceError(Exception):
    """Base controlled exception for ROADGUARD traffic forecast inference."""


class ArtifactNotFoundError(ForecastInferenceError):
    """Raised when a required trained model or preprocessing artifact is missing."""


class ArtifactCompatibilityError(ForecastInferenceError):
    """Raised when saved model or metadata artifacts are corrupt or incompatible."""


class ForecastValidationError(ForecastInferenceError):
    """Raised when an inference request fails schema, sequence, or feature validation."""


@dataclass(frozen=True)
class HistoricalObservation:
    """Single historical traffic measurement at a discrete timestamp."""

    timestamp: Union[str, datetime, pd.Timestamp]
    traffic_speed: Optional[float]


@dataclass(frozen=True)
class ForecastRequest:
    """Structured inference input contract for traffic speed prediction."""

    dataset_id: str
    sensor_id: str
    forecast_horizon_minutes: int
    timestamp: Optional[Union[str, datetime, pd.Timestamp]] = None
    historical_observations: Optional[
        Sequence[Union[HistoricalObservation, Mapping[str, Any]]]
    ] = None
    engineered_features: Optional[Mapping[str, float]] = None
    engineered_feature_order: Optional[Sequence[str]] = None
    features_are_scaled: bool = False
    sensor_index: Optional[int] = None
    road_id: Optional[str] = None


@dataclass(frozen=True)
class ForecastPrediction:
    """Structured prediction output contract for backend services."""

    prediction_id: str
    dataset_id: str
    sensor_id: str
    road_id: Optional[str]
    prediction_timestamp: str
    forecast_timestamp: str
    forecast_horizon_minutes: int
    predicted_value: float
    target_name: str
    target_unit: str
    model_name: str
    model_version: str
    input_timestamp: str
    prediction_status: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize prediction output as a JSON-safe dictionary."""
        return asdict(self)


@dataclass
class DatasetInferenceBundle:
    """Loaded model and preprocessing artifacts for one independent dataset."""

    dataset_id: str
    source_dataset: str
    models_by_horizon: Dict[int, xgb.XGBRegressor]
    model_paths: Dict[int, Path]
    model_versions: Dict[int, str]
    feature_order: Tuple[str, ...]
    scaler_params: Dict[str, Dict[str, float]]
    zero_is_missing: bool
    model_config: Dict[str, Any]
    training_metadata: Dict[str, Any]
    sensor_index_map: Dict[str, int]
    verified_road_map: Dict[str, str]
    sampling_interval_minutes: int = 5
    history_window_steps: int = 12
    target_name: str = "traffic_speed"
    target_unit: str = "mph"


def _read_json_artifact(path: Path, description: str) -> Any:
    if not path.exists():
        raise ArtifactNotFoundError(
            f"Missing required {description} artifact at '{path}'."
        )
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ArtifactCompatibilityError(
            f"Corrupt or unreadable {description} JSON at '{path}': {exc}"
        ) from exc


def _load_sensor_registry(
    sensor_inventory_path: Optional[Path],
    dataset_id: str,
) -> Tuple[Dict[str, int], Dict[str, str]]:
    """Load verified sensor_id -> sensor_index (and verified road_id if present)."""
    if sensor_inventory_path is None or not Path(sensor_inventory_path).exists():
        return {}, {}

    try:
        df = pd.read_csv(
            sensor_inventory_path,
            dtype={"dataset_id": str, "sensor_id": str},
        )
    except Exception as exc:
        raise ArtifactCompatibilityError(
            f"Failed to read sensor inventory at '{sensor_inventory_path}': {exc}"
        ) from exc

    required = {"dataset_id", "sensor_id", "sensor_index"}
    if not required.issubset(df.columns):
        raise ArtifactCompatibilityError(
            f"Sensor inventory at '{sensor_inventory_path}' missing required columns {sorted(required)}."
        )

    sub = df[df["dataset_id"] == dataset_id]
    sensor_map: Dict[str, int] = {}
    road_map: Dict[str, str] = {}
    for _, row in sub.iterrows():
        sid = str(row["sensor_id"])
        sensor_map[sid] = int(row["sensor_index"])
        if "road_id" in sub.columns and pd.notna(row["road_id"]):
            r_val = str(row["road_id"]).strip()
            if r_val and r_val.lower() not in {"none", "nan", "null"}:
                road_map[sid] = r_val
    return sensor_map, road_map


def load_dataset_inference_bundle(
    dataset_id: str,
    models_dir: Path = DEFAULT_XGBOOST_MODELS_DIR,
    supported_horizons: Sequence[int] = (15, 30, 60),
    dataset_spec: Optional[DatasetForecastSpec] = None,
    sensor_inventory_path: Optional[Path] = DEFAULT_SENSOR_INVENTORY_CSV,
    history_window_steps: int = 12,
) -> DatasetInferenceBundle:
    """Load and validate all trained XGBoost models and preprocessing metadata for a dataset."""
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ForecastValidationError("dataset_id must be a non-empty string.")

    spec = dataset_spec or DEFAULT_DATASET_SPECS.get(dataset_id)
    ds_dir = Path(models_dir) / dataset_id
    if not ds_dir.exists():
        raise ArtifactNotFoundError(
            f"XGBoost model directory not found for dataset '{dataset_id}' at '{ds_dir}'."
        )

    # 1. Load & validate feature ordering
    feature_list_raw = _read_json_artifact(ds_dir / "feature_list.json", "feature_list")
    if not isinstance(feature_list_raw, list) or not all(
        isinstance(x, str) for x in feature_list_raw
    ):
        raise ArtifactCompatibilityError(
            f"Invalid feature_list.json structure in '{ds_dir / 'feature_list.json'}'."
        )
    expected_features = list(XGBOOST_FEATURE_NAMES)
    if feature_list_raw != expected_features:
        raise ArtifactCompatibilityError(
            f"Feature order mismatch in '{ds_dir / 'feature_list.json'}': "
            f"expected {expected_features}, found {feature_list_raw}."
        )

    # 2. Load & validate preprocessing metadata & scaler params
    pre_meta = _read_json_artifact(
        ds_dir / "preprocessing_metadata.json", "preprocessing_metadata"
    )
    if not isinstance(pre_meta, dict) or "scaler_params" not in pre_meta:
        raise ArtifactCompatibilityError(
            f"preprocessing_metadata.json missing 'scaler_params' in '{ds_dir}'."
        )
    if pre_meta.get("dataset_id") != dataset_id:
        raise ArtifactCompatibilityError(
            f"Artifact dataset_id mismatch: expected '{dataset_id}', found '{pre_meta.get('dataset_id')}'."
        )
    scaler_params = pre_meta["scaler_params"]
    if not isinstance(scaler_params, dict):
        raise ArtifactCompatibilityError("scaler_params must be a JSON object.")
    for req_key in _REQUIRED_SCALER_KEYS:
        entry = scaler_params.get(req_key)
        if not isinstance(entry, dict) or "mean" not in entry or "std" not in entry:
            raise ArtifactCompatibilityError(
                f"scaler_params missing required statistics for '{req_key}' in '{ds_dir}'."
            )
    zero_is_missing = bool(pre_meta.get("zero_is_missing", True))

    # 3. Load model_config and training_metadata
    model_config = _read_json_artifact(ds_dir / "model_config.json", "model_config")
    training_metadata = _read_json_artifact(
        ds_dir / "training_metadata.json", "training_metadata"
    )
    if not isinstance(model_config, dict) or not isinstance(training_metadata, dict):
        raise ArtifactCompatibilityError(
            f"model_config.json and training_metadata.json must be JSON objects in '{ds_dir}'."
        )
    xgb_ver = str(training_metadata.get("xgboost_version", xgb.__version__))

    # 4. Load per-horizon XGBoost binaries
    models_by_horizon: Dict[int, xgb.XGBRegressor] = {}
    model_paths: Dict[int, Path] = {}
    model_versions: Dict[int, str] = {}

    for horizon in supported_horizons:
        h_path = ds_dir / f"xgb_horizon_{horizon}min.ubj"
        if not h_path.exists():
            raise ArtifactNotFoundError(
                f"Missing trained XGBoost model for '{dataset_id}' ({horizon}min) at '{h_path}'."
            )
        try:
            booster = load_xgboost_model(h_path)
            n_feat = getattr(booster, "n_features_in_", None)
            if n_feat is not None and int(n_feat) != len(XGBOOST_FEATURE_NAMES):
                raise ArtifactCompatibilityError(
                    f"Model '{h_path}' expects {n_feat} features, expected {len(XGBOOST_FEATURE_NAMES)}."
                )
        except ArtifactCompatibilityError:
            raise
        except Exception as exc:
            raise ArtifactCompatibilityError(
                f"Failed to load XGBoost model artifact '{h_path}': {exc}"
            ) from exc

        models_by_horizon[int(horizon)] = booster
        model_paths[int(horizon)] = h_path
        model_versions[int(horizon)] = f"xgboost-{xgb_ver}-{dataset_id}-{horizon}min"

    # 5. Sensor registry (never fabricates road IDs)
    sensor_index_map, verified_road_map = _load_sensor_registry(
        sensor_inventory_path, dataset_id
    )
    if not sensor_index_map and isinstance(pre_meta.get("sensor_index_map"), dict):
        sensor_index_map = {
            str(k): int(v) for k, v in pre_meta["sensor_index_map"].items()
        }

    sampling_interval = spec.sampling_interval_minutes if spec else 5
    source_dataset = spec.source_dataset if spec else dataset_id.upper()
    target_unit = spec.unit if spec else "mph"

    logger.info(
        "Loaded XGBoost inference bundle for '%s' (%d horizons, %d registered sensors).",
        dataset_id,
        len(models_by_horizon),
        len(sensor_index_map),
    )

    return DatasetInferenceBundle(
        dataset_id=dataset_id,
        source_dataset=source_dataset,
        models_by_horizon=models_by_horizon,
        model_paths=model_paths,
        model_versions=model_versions,
        feature_order=tuple(feature_list_raw),
        scaler_params=scaler_params,
        zero_is_missing=zero_is_missing,
        model_config=model_config,
        training_metadata=training_metadata,
        sensor_index_map=sensor_index_map,
        verified_road_map=verified_road_map,
        sampling_interval_minutes=sampling_interval,
        history_window_steps=history_window_steps,
        target_name="traffic_speed",
        target_unit=target_unit,
    )


def _parse_timestamp(value: Any, field_name: str = "timestamp") -> pd.Timestamp:
    if value is None or isinstance(value, bool):
        raise ForecastValidationError(f"'{field_name}' must be a valid timestamp.")
    try:
        ts = pd.Timestamp(value)
    except Exception as exc:
        raise ForecastValidationError(
            f"Invalid {field_name} format '{value}': {exc}"
        ) from exc
    if pd.isna(ts):
        raise ForecastValidationError(f"'{field_name}' cannot be NaT.")
    return ts


def _format_iso(ts: pd.Timestamp) -> str:
    return ts.isoformat()


def _resolve_sensor_index_and_road(
    request: ForecastRequest,
    bundle: Optional[DatasetInferenceBundle],
) -> Tuple[int, Optional[str]]:
    if not isinstance(request.sensor_id, str) or not request.sensor_id.strip():
        raise ForecastValidationError("sensor_id must be a non-empty string.")
    sid = request.sensor_id.strip()

    if bundle is not None and bundle.sensor_index_map:
        if sid not in bundle.sensor_index_map:
            raise ForecastValidationError(
                f"Unknown sensor_id '{sid}' for dataset '{bundle.dataset_id}'."
            )
        resolved_idx = bundle.sensor_index_map[sid]
        if request.sensor_index is not None and int(request.sensor_index) != resolved_idx:
            raise ForecastValidationError(
                f"Provided sensor_index={request.sensor_index} conflicts with registered "
                f"index={resolved_idx} for sensor '{sid}'."
            )
        road_id = bundle.verified_road_map.get(sid)
    else:
        if request.sensor_index is None:
            raise ForecastValidationError(
                f"Cannot resolve sensor_index for sensor '{sid}': provide sensor_index or load sensor metadata."
            )
        if isinstance(request.sensor_index, bool) or int(request.sensor_index) < 0:
            raise ForecastValidationError("sensor_index must be a non-negative integer.")
        resolved_idx = int(request.sensor_index)
        road_id = None

    # Never fabricate or accept unverified synthetic road IDs unless verified mapping confirms it
    if request.road_id is not None:
        req_road = str(request.road_id).strip()
        if road_id is None or req_road != road_id:
            raise ForecastValidationError(
                f"Unverified road_id '{request.road_id}' rejected: no verified sensor-to-road mapping exists for sensor '{sid}'."
            )

    return resolved_idx, road_id


def _normalize_observations(
    observations: Sequence[Union[HistoricalObservation, Mapping[str, Any]]],
    origin_ts: Optional[pd.Timestamp],
    expected_interval_minutes: int,
    min_steps: int,
) -> Tuple[pd.Timestamp, np.ndarray]:
    """Validate historical sequence length, ordering, interval regularity, and no future leakage."""
    if not observations:
        raise ForecastValidationError(
            "historical_observations must not be empty."
        )

    parsed: List[Tuple[pd.Timestamp, float]] = []
    for i, item in enumerate(observations):
        if isinstance(item, HistoricalObservation):
            raw_ts, raw_spd = item.timestamp, item.traffic_speed
        elif isinstance(item, Mapping):
            if "timestamp" not in item or "traffic_speed" not in item:
                raise ForecastValidationError(
                    f"Observation at index {i} must contain 'timestamp' and 'traffic_speed'."
                )
            raw_ts, raw_spd = item["timestamp"], item["traffic_speed"]
        else:
            raise ForecastValidationError(
                f"Unsupported observation type at index {i}: {type(item).__name__}."
            )

        obs_ts = _parse_timestamp(raw_ts, field_name=f"historical_observations[{i}].timestamp")
        if raw_spd is None or isinstance(raw_spd, bool):
            raise ForecastValidationError(
                f"Missing or invalid traffic_speed at observation index {i}."
            )
        try:
            spd_val = float(raw_spd)
        except (TypeError, ValueError) as exc:
            raise ForecastValidationError(
                f"Non-numeric traffic_speed '{raw_spd}' at observation index {i}."
            ) from exc
        if not np.isfinite(spd_val) or spd_val < 0.0 or spd_val > 120.0:
            raise ForecastValidationError(
                f"Out-of-range traffic_speed={spd_val} at index {i}; must be finite in [0.0, 120.0]."
            )
        parsed.append((obs_ts, spd_val))

    # Chronological monotonicity (strictly increasing, no duplicates, no unsorted future rows)
    timestamps = [p[0] for p in parsed]
    for i in range(1, len(timestamps)):
        if timestamps[i] <= timestamps[i - 1]:
            raise ForecastValidationError(
                f"historical_observations must be strictly chronological with no duplicates "
                f"(index {i-1}='{timestamps[i-1]}', index {i}='{timestamps[i]}')."
            )
        gap_sec = (timestamps[i] - timestamps[i - 1]).total_seconds()
        expected_sec = expected_interval_minutes * 60.0
        if abs(gap_sec - expected_sec) > 1e-6:
            raise ForecastValidationError(
                f"Missing historical observation or irregular interval between '{timestamps[i-1]}' and "
                f"'{timestamps[i]}': expected {expected_interval_minutes}min, got {gap_sec/60.0:.2f}min."
            )

    last_obs_ts = timestamps[-1]
    if origin_ts is not None:
        if any(ts > origin_ts for ts in timestamps):
            raise ForecastValidationError(
                f"Future information leakage detected: historical_observations contains timestamp after origin '{origin_ts}'."
            )
        if last_obs_ts != origin_ts:
            raise ForecastValidationError(
                f"Latest historical observation '{last_obs_ts}' does not align with origin timestamp '{origin_ts}'."
            )
    else:
        origin_ts = last_obs_ts

    if len(parsed) < min_steps:
        raise ForecastValidationError(
            f"Insufficient historical observations: received {len(parsed)}, require at least {min_steps} contiguous steps."
        )

    speeds = np.asarray([p[1] for p in parsed], dtype=np.float32)
    return origin_ts, speeds


def _scale_value(
    value: float,
    feature_name: str,
    scaler_params: Mapping[str, Mapping[str, float]],
    zero_is_missing: bool,
) -> float:
    if not np.isfinite(value):
        return float("nan")
    if zero_is_missing and feature_name in _SCALED_SPEED_FEATURES and value == 0.0:
        return float("nan")
    if feature_name in _SCALED_SPEED_FEATURES or feature_name in (
        "speed_rolling_std",
        "speed_change",
    ):
        stats = scaler_params.get(feature_name) or scaler_params.get("traffic_speed")
        if stats is not None:
            mean = float(stats["mean"])
            std = float(stats["std"]) if float(stats["std"]) > 1e-8 else 1.0
            return float(np.float32((np.float32(value) - np.float32(mean)) / np.float32(std)))
    return float(np.float32(value))


def _build_feature_vector_from_history(
    origin_ts: pd.Timestamp,
    speeds: np.ndarray,
    sensor_index: int,
    bundle: DatasetInferenceBundle,
) -> np.ndarray:
    """Reproduce A17/A19 feature engineering + train-only Z-score scaling at origin t."""
    cur_speed = float(speeds[-1])
    lag_1 = float(speeds[-2])
    lag_2 = float(speeds[-3])
    lag_3 = float(speeds[-4])
    lag_6 = float(speeds[-7])
    lag_11 = float(speeds[-12])

    # Rolling window of lag_1 over past `history_window_steps` points [t-12 .. t-1] (or [t-11..t-1] if len==12)
    hist_window_before_t = speeds[:-1][-bundle.history_window_steps :].astype(np.float64)
    rolling_mean = float(np.mean(hist_window_before_t))
    rolling_std = float(np.std(hist_window_before_t, ddof=0))
    speed_change = float(cur_speed - lag_1)

    hour = int(origin_ts.hour)
    dow = int(origin_ts.dayofweek)
    hour_angle = 2.0 * np.pi * hour / 24.0
    day_angle = 2.0 * np.pi * dow / 7.0

    raw_features: Dict[str, float] = {
        "traffic_speed": cur_speed,
        "speed_lag_1": lag_1,
        "speed_lag_2": lag_2,
        "speed_lag_3": lag_3,
        "speed_lag_6": lag_6,
        "speed_lag_11": lag_11,
        "speed_rolling_mean": rolling_mean,
        "speed_rolling_std": rolling_std,
        "speed_change": speed_change,
        "hour_sin": float(np.float32(np.sin(hour_angle))),
        "hour_cos": float(np.float32(np.cos(hour_angle))),
        "day_sin": float(np.float32(np.sin(day_angle))),
        "day_cos": float(np.float32(np.cos(day_angle))),
        "is_weekend": float(1.0 if dow >= 5 else 0.0),
        "is_rush_hour": float(1.0 if (7 <= hour <= 10 or 16 <= hour <= 19) else 0.0),
        "origin_is_zero": float(1.0 if cur_speed == 0.0 else 0.0),
        "sensor_index": float(sensor_index),
    }

    vec = np.empty(len(bundle.feature_order), dtype=np.float32)
    for idx, fname in enumerate(bundle.feature_order):
        val = raw_features[fname]
        if fname in ("hour_sin", "hour_cos", "day_sin", "day_cos", "is_weekend", "is_rush_hour", "origin_is_zero", "sensor_index"):
            vec[idx] = np.float32(val)
        else:
            vec[idx] = np.float32(
                _scale_value(val, fname, bundle.scaler_params, bundle.zero_is_missing)
            )
    return vec


def _build_feature_vector_from_dict(
    request: ForecastRequest,
    sensor_index: int,
    bundle: DatasetInferenceBundle,
) -> np.ndarray:
    """Validate explicit pre-engineered feature mapping and exact ordering."""
    assert request.engineered_features is not None
    feats = request.engineered_features
    expected = list(bundle.feature_order)

    provided_order = (
        list(request.engineered_feature_order)
        if request.engineered_feature_order is not None
        else list(feats.keys())
    )
    if provided_order != expected:
        raise ForecastValidationError(
            f"Feature ordering mismatch: expected {expected}, received {provided_order}."
        )
    missing = [f for f in expected if f not in feats]
    if missing:
        raise ForecastValidationError(f"Missing required engineered features: {missing}.")

    vec = np.empty(len(expected), dtype=np.float32)
    for idx, fname in enumerate(expected):
        raw_val = feats[fname]
        if raw_val is None or isinstance(raw_val, bool):
            raise ForecastValidationError(f"Feature '{fname}' has invalid value: {raw_val!r}.")
        try:
            fval = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ForecastValidationError(
                f"Feature '{fname}' must be numeric, got {raw_val!r}."
            ) from exc

        if fname == "sensor_index" and int(round(fval)) != sensor_index:
            raise ForecastValidationError(
                f"Engineered feature sensor_index={fval} does not match resolved sensor_index={sensor_index}."
            )

        if request.features_are_scaled:
            vec[idx] = np.float32(fval)
        elif fname in (
            "hour_sin",
            "hour_cos",
            "day_sin",
            "day_cos",
            "is_weekend",
            "is_rush_hour",
            "origin_is_zero",
            "sensor_index",
        ):
            vec[idx] = np.float32(fval)
        else:
            # Map lag_k scaling parameters to traffic_speed stats if unscaled
            scaler_key = (
                "traffic_speed"
                if fname in ("speed_lag_3", "speed_lag_6", "speed_lag_11")
                else fname
            )
            stats = bundle.scaler_params.get(scaler_key) or bundle.scaler_params["traffic_speed"]
            if bundle.zero_is_missing and fname in _SCALED_SPEED_FEATURES and fval == 0.0:
                vec[idx] = np.nan
            elif not np.isfinite(fval):
                vec[idx] = np.nan
            else:
                mean = float(stats["mean"])
                std = float(stats["std"]) if float(stats["std"]) > 1e-8 else 1.0
                vec[idx] = np.float32((np.float32(fval) - np.float32(mean)) / np.float32(std))
    return vec


class TrafficForecastEngine:
    """Thread-safe reusable forecasting inference engine for ROADGUARD backend services."""

    def __init__(
        self,
        models_dir: Path = DEFAULT_XGBOOST_MODELS_DIR,
        supported_horizons: Sequence[int] = (15, 30, 60),
        sensor_inventory_path: Optional[Path] = DEFAULT_SENSOR_INVENTORY_CSV,
        allow_baseline_fallback: bool = False,
        history_window_steps: int = 12,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.supported_horizons = tuple(int(h) for h in supported_horizons)
        self.sensor_inventory_path = (
            Path(sensor_inventory_path) if sensor_inventory_path is not None else None
        )
        self.allow_baseline_fallback = bool(allow_baseline_fallback)
        self.history_window_steps = int(history_window_steps)
        self._lock = threading.RLock()
        self._bundles: Dict[str, DatasetInferenceBundle] = {}

    def load_dataset(self, dataset_id: str, force_reload: bool = False) -> DatasetInferenceBundle:
        """Load and cache trained model and preprocessing artifacts for one dataset."""
        with self._lock:
            if not force_reload and dataset_id in self._bundles:
                return self._bundles[dataset_id]
            bundle = load_dataset_inference_bundle(
                dataset_id=dataset_id,
                models_dir=self.models_dir,
                supported_horizons=self.supported_horizons,
                sensor_inventory_path=self.sensor_inventory_path,
                history_window_steps=self.history_window_steps,
            )
            self._bundles[dataset_id] = bundle
            return bundle

    def get_model_info(self, dataset_id: str) -> Dict[str, Any]:
        """Return loaded model versions, artifact paths, and preprocessing contract metadata."""
        bundle = self.load_dataset(dataset_id)
        return {
            "dataset_id": bundle.dataset_id,
            "source_dataset": bundle.source_dataset,
            "selected_model": "XGBoost",
            "supported_horizons_minutes": sorted(bundle.models_by_horizon.keys()),
            "model_versions": {f"{h}min": v for h, v in bundle.model_versions.items()},
            "model_paths": {f"{h}min": str(p) for h, p in bundle.model_paths.items()},
            "feature_order": list(bundle.feature_order),
            "history_window_steps": bundle.history_window_steps,
            "sampling_interval_minutes": bundle.sampling_interval_minutes,
            "zero_is_missing": bundle.zero_is_missing,
            "registered_sensors": len(bundle.sensor_index_map),
            "verified_road_mappings": len(bundle.verified_road_map),
        }

    def _validate_horizon(self, horizon: Any) -> int:
        if isinstance(horizon, bool) or not isinstance(horizon, int):
            raise ForecastValidationError(
                f"forecast_horizon_minutes must be an integer, got {horizon!r}."
            )
        if horizon not in self.supported_horizons:
            raise ForecastValidationError(
                f"Unsupported forecast horizon {horizon}min; supported horizons are {list(self.supported_horizons)}."
            )
        return int(horizon)

    def _predict_baseline_fallback(
        self,
        request: ForecastRequest,
        origin_ts: pd.Timestamp,
        speeds: np.ndarray,
        road_id: Optional[str],
    ) -> ForecastPrediction:
        valid = speeds[speeds > 0.0]
        if valid.size == 0:
            raise ForecastValidationError(
                f"Explicit Persistence fallback cannot predict when all {len(speeds)} recent observations are 0.0."
            )
        pred_val = float(valid[-1])
        pred_utc = datetime.now(timezone.utc).isoformat()
        forecast_ts = origin_ts + timedelta(minutes=request.forecast_horizon_minutes)
        return ForecastPrediction(
            prediction_id=str(uuid.uuid4()),
            dataset_id=request.dataset_id,
            sensor_id=request.sensor_id.strip(),
            road_id=road_id,
            prediction_timestamp=pred_utc,
            forecast_timestamp=_format_iso(forecast_ts),
            forecast_horizon_minutes=request.forecast_horizon_minutes,
            predicted_value=round(pred_val, 4),
            target_name="traffic_speed",
            target_unit="mph",
            model_name="Persistence (Explicit Baseline Fallback)",
            model_version="baseline-persistence-a18",
            input_timestamp=_format_iso(origin_ts),
            prediction_status="BASELINE_FALLBACK",
        )

    def _prepare_single_input(
        self,
        request: ForecastRequest,
        bundle: Optional[DatasetInferenceBundle],
    ) -> Tuple[pd.Timestamp, Optional[np.ndarray], Optional[np.ndarray], Optional[str]]:
        if not isinstance(request.dataset_id, str) or not request.dataset_id.strip():
            raise ForecastValidationError("dataset_id must be a non-empty string.")
        self._validate_horizon(request.forecast_horizon_minutes)

        parsed_origin = (
            _parse_timestamp(request.timestamp, field_name="timestamp")
            if request.timestamp is not None
            else None
        )
        sensor_index, road_id = _resolve_sensor_index_and_road(request, bundle)

        has_hist = request.historical_observations is not None
        has_eng = request.engineered_features is not None
        if not has_hist and not has_eng:
            raise ForecastValidationError(
                "ForecastRequest must provide either 'historical_observations' or 'engineered_features'."
            )

        speeds: Optional[np.ndarray] = None
        if has_hist:
            origin_ts, speeds = _normalize_observations(
                request.historical_observations,  # type: ignore[arg-type]
                origin_ts=parsed_origin,
                expected_interval_minutes=bundle.sampling_interval_minutes if bundle else 5,
                min_steps=bundle.history_window_steps if bundle else self.history_window_steps,
            )
        else:
            if parsed_origin is None:
                raise ForecastValidationError(
                    "'timestamp' is required when using pre-engineered features."
                )
            origin_ts = parsed_origin

        if bundle is None:
            return origin_ts, None, speeds, road_id

        if has_eng:
            fvec = _build_feature_vector_from_dict(request, sensor_index, bundle)
        else:
            assert speeds is not None
            fvec = _build_feature_vector_from_history(origin_ts, speeds, sensor_index, bundle)
        return origin_ts, fvec, speeds, road_id

    def predict(self, request: ForecastRequest) -> ForecastPrediction:
        """Validate a single request and generate a structured traffic speed forecast."""
        return self.predict_batch([request])[0]

    def predict_batch(self, requests: Sequence[ForecastRequest]) -> List[ForecastPrediction]:
        """Validate and run vectorized batch inference grouped by (dataset_id, horizon)."""
        if not requests:
            raise ForecastValidationError("requests batch must not be empty.")

        prepared: List[
            Tuple[int, ForecastRequest, Optional[DatasetInferenceBundle], pd.Timestamp, Optional[np.ndarray], Optional[np.ndarray], Optional[str]]
        ] = []

        for idx, req in enumerate(requests):
            if not isinstance(req, ForecastRequest):
                raise ForecastValidationError(
                    f"Batch element at index {idx} must be a ForecastRequest instance."
                )
            self._validate_horizon(req.forecast_horizon_minutes)

            bundle: Optional[DatasetInferenceBundle] = None
            try:
                bundle = self.load_dataset(req.dataset_id)
            except (ArtifactNotFoundError, ArtifactCompatibilityError) as err:
                if not self.allow_baseline_fallback:
                    raise
                if req.historical_observations is None:
                    raise ArtifactNotFoundError(
                        f"Selected XGBoost model unavailable ({err}) and explicit baseline fallback requires historical_observations."
                    ) from err
                logger.warning(
                    "Selected model unavailable for '%s'; running explicit Persistence baseline fallback: %s",
                    req.dataset_id,
                    err,
                )

            origin_ts, fvec, speeds, road_id = self._prepare_single_input(req, bundle)
            prepared.append((idx, req, bundle, origin_ts, fvec, speeds, road_id))

        results: List[Optional[ForecastPrediction]] = [None] * len(requests)
        grouped: Dict[Tuple[str, int], List[int]] = {}
        pred_utc = datetime.now(timezone.utc).isoformat()

        for pos, (orig_idx, req, bundle, origin_ts, fvec, speeds, road_id) in enumerate(prepared):
            if bundle is None:
                assert speeds is not None
                results[orig_idx] = self._predict_baseline_fallback(
                    req, origin_ts, speeds, road_id
                )
            else:
                key = (req.dataset_id, req.forecast_horizon_minutes)
                grouped.setdefault(key, []).append(pos)

        for (ds_id, horizon), positions in grouped.items():
            bundle = self._bundles[ds_id]
            model = bundle.models_by_horizon[horizon]
            version = bundle.model_versions[horizon]
            x_batch = np.vstack([prepared[p][4] for p in positions]).astype(np.float32)
            preds = model.predict(x_batch).astype(np.float64)

            for p_idx, y_hat in zip(positions, preds):
                orig_idx, req, _, origin_ts, _, _, road_id = prepared[p_idx]
                forecast_ts = origin_ts + timedelta(minutes=horizon)
                results[orig_idx] = ForecastPrediction(
                    prediction_id=str(uuid.uuid4()),
                    dataset_id=ds_id,
                    sensor_id=req.sensor_id.strip(),
                    road_id=road_id,
                    prediction_timestamp=pred_utc,
                    forecast_timestamp=_format_iso(forecast_ts),
                    forecast_horizon_minutes=horizon,
                    predicted_value=round(float(y_hat), 4),
                    target_name=bundle.target_name,
                    target_unit=bundle.target_unit,
                    model_name="XGBoost",
                    model_version=version,
                    input_timestamp=_format_iso(origin_ts),
                    prediction_status="OK",
                )

        return [res for res in results if res is not None]


def load_inference_engine(
    models_dir: Path = DEFAULT_XGBOOST_MODELS_DIR,
    preload_datasets: Sequence[str] = (),
    allow_baseline_fallback: bool = False,
) -> TrafficForecastEngine:
    """Convenience factory to create and optionally preload a TrafficForecastEngine."""
    engine = TrafficForecastEngine(
        models_dir=models_dir,
        allow_baseline_fallback=allow_baseline_fallback,
    )
    for ds_id in preload_datasets:
        engine.load_dataset(ds_id)
    return engine


def predict_traffic_speed(
    request: ForecastRequest,
    engine: Optional[TrafficForecastEngine] = None,
) -> ForecastPrediction:
    """Module-level prediction helper using a shared or fresh TrafficForecastEngine."""
    active_engine = engine or TrafficForecastEngine()
    return active_engine.predict(request)


def predict_traffic_speed_batch(
    requests: Sequence[ForecastRequest],
    engine: Optional[TrafficForecastEngine] = None,
) -> List[ForecastPrediction]:
    """Module-level batch prediction helper."""
    active_engine = engine or TrafficForecastEngine()
    return active_engine.predict_batch(requests)
