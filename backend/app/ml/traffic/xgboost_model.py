"""XGBoost traffic speed forecasting model, training, serialization, and evaluation (A19).

Reuses A17/A18 splits, train-only scalers, exact timestamp-delta target alignment,
and evaluation metrics so comparisons against A18 baselines are strictly apples-to-apples.
"""

from dataclasses import asdict, dataclass
import gc
import inspect
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb

from .baselines import compute_forecast_metrics
from .forecasting_config import PROJECT_ROOT, DatasetForecastSpec, ForecastingConfig
from .forecasting_data import (
    DatasetPanel,
    SplitBoundaries,
    build_horizon_targets,
    fit_train_scaler,
)

logger = logging.getLogger("roadguard.traffic.xgboost_model")

DEFAULT_XGBOOST_MODELS_DIR = PROJECT_ROOT / "models" / "traffic" / "xgboost"

XGBOOST_FEATURE_NAMES: Tuple[str, ...] = (
    "traffic_speed",
    "speed_lag_1",
    "speed_lag_2",
    "speed_lag_3",
    "speed_lag_6",
    "speed_lag_11",
    "speed_rolling_mean",
    "speed_rolling_std",
    "speed_change",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "is_weekend",
    "is_rush_hour",
    "origin_is_zero",
    "sensor_index",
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


@dataclass(frozen=True)
class XGBoostForecastConfig:
    """Hyperparameters and training configuration for A19 XGBoost forecasters."""

    n_estimators: int = 300
    max_depth: int = 6
    learning_rate: float = 0.08
    subsample: float = 0.85
    colsample_bytree: float = 0.85
    min_child_weight: float = 5.0
    reg_alpha: float = 0.0
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 20
    random_state: int = 42
    tree_method: str = "hist"
    n_jobs: int = -1
    max_train_samples: Optional[int] = 2_000_000
    models_dir: Path = DEFAULT_XGBOOST_MODELS_DIR

    def __post_init__(self) -> None:
        if self.n_estimators <= 0:
            raise ValueError("n_estimators must be > 0.")
        if self.max_depth <= 0:
            raise ValueError("max_depth must be > 0.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0.")
        if self.max_train_samples is not None and self.max_train_samples <= 0:
            raise ValueError("max_train_samples must be > 0 when provided.")
        object.__setattr__(self, "models_dir", Path(self.models_dir))


def build_feature_matrix_for_slice(
    panel: DatasetPanel,
    start_idx: int,
    end_idx: int,
    scaler_params: Dict[str, Dict[str, float]],
    zero_is_missing: bool = True,
) -> np.ndarray:
    """Build ordered (T_slice, N, F_xgb) feature tensor strictly within [start_idx, end_idx).

    Applies train-only Z-score scaling to continuous speed/rolling features while
    masking 0.0 speed dropouts to NaN for native XGBoost missing-value handling.
    """
    n_t = end_idx - start_idx
    n_s = len(panel.sensor_ids)
    n_f = len(XGBOOST_FEATURE_NAMES)

    feat_idx_map = {name: i for i, name in enumerate(panel.feature_names)}
    speed_slice = panel.data[start_idx:end_idx, :, panel.speed_index].astype(np.float32, copy=True)
    raw_origin_is_zero = (speed_slice == 0.0).astype(np.float32)

    out = np.full((n_t, n_s, n_f), np.nan, dtype=np.float32)
    speed_mean = float(scaler_params.get("traffic_speed", {}).get("mean", 0.0))
    speed_std = float(scaler_params.get("traffic_speed", {}).get("std", 1.0)) or 1.0

    for out_i, fname in enumerate(XGBOOST_FEATURE_NAMES):
        if fname in ("speed_lag_3", "speed_lag_6", "speed_lag_11"):
            lag_k = int(fname.split("_")[-1])
            arr = np.full((n_t, n_s), np.nan, dtype=np.float32)
            if n_t > lag_k:
                arr[lag_k:, :] = speed_slice[:-lag_k, :]
            if zero_is_missing:
                arr[arr == 0.0] = np.nan
            arr = (arr - np.float32(speed_mean)) / np.float32(speed_std)
            out[:, :, out_i] = arr
        elif fname == "origin_is_zero":
            out[:, :, out_i] = raw_origin_is_zero
        elif fname == "sensor_index":
            sensor_col = np.arange(n_s, dtype=np.float32)[np.newaxis, :]
            out[:, :, out_i] = np.repeat(sensor_col, n_t, axis=0)
        else:
            if fname not in feat_idx_map:
                raise KeyError(f"Required input feature '{fname}' missing from DatasetPanel.")
            arr = panel.data[start_idx:end_idx, :, feat_idx_map[fname]].astype(np.float32, copy=True)
            if zero_is_missing and fname in _SCALED_SPEED_FEATURES:
                arr[arr == 0.0] = np.nan
            if fname in _SCALED_SPEED_FEATURES or fname in ("speed_rolling_std", "speed_change"):
                p = scaler_params.get(fname, {"mean": 0.0, "std": 1.0})
                m_val = np.float32(p["mean"])
                s_val = np.float32(p["std"] if p["std"] > 1e-8 else 1.0)
                arr = (arr - m_val) / s_val
            out[:, :, out_i] = arr

    return out


def _flatten_valid_samples(
    feature_tensor: np.ndarray,
    y_target: np.ndarray,
    zero_is_missing: bool = True,
    max_samples: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Flatten (T_slice, N, F) -> (M, F) keeping only valid non-missing targets."""
    valid = np.isfinite(y_target)
    if zero_is_missing:
        valid &= y_target > 0.0
    else:
        valid &= y_target >= 0.0

    flat_x = feature_tensor[valid]
    flat_y = y_target[valid].astype(np.float32)

    if max_samples is not None and len(flat_y) > max_samples:
        # Deterministic uniform chronological stride across training observations
        idx = np.linspace(0, len(flat_y) - 1, num=max_samples, dtype=np.int64)
        flat_x = flat_x[idx]
        flat_y = flat_y[idx]

    return flat_x, flat_y


def _split_targets_strict(
    panel: DatasetPanel,
    start_idx: int,
    end_idx: int,
    horizon_minutes: int,
    zero_is_missing: bool = True,
) -> np.ndarray:
    """Extract targets y(ts[t] + H) strictly confined within [start_idx, end_idx)."""
    speed_mat = panel.data[:, :, panel.speed_index]
    y_all, _ = build_horizon_targets(
        panel.timestamps,
        speed_mat,
        horizon_minutes=horizon_minutes,
        zero_is_missing=zero_is_missing,
    )
    y_slice = y_all[start_idx:end_idx].copy()
    delta = pd.Timedelta(minutes=horizon_minutes)
    split_end_ts = panel.timestamps[end_idx - 1]
    for offset in range(end_idx - start_idx):
        if panel.timestamps[start_idx + offset] + delta > split_end_ts:
            y_slice[offset, :] = np.nan
    return y_slice


def _create_xgb_regressor(xgb_cfg: XGBoostForecastConfig) -> xgb.XGBRegressor:
    kwargs: Dict[str, Any] = {
        "n_estimators": xgb_cfg.n_estimators,
        "max_depth": xgb_cfg.max_depth,
        "learning_rate": xgb_cfg.learning_rate,
        "subsample": xgb_cfg.subsample,
        "colsample_bytree": xgb_cfg.colsample_bytree,
        "min_child_weight": xgb_cfg.min_child_weight,
        "reg_alpha": xgb_cfg.reg_alpha,
        "reg_lambda": xgb_cfg.reg_lambda,
        "random_state": xgb_cfg.random_state,
        "tree_method": xgb_cfg.tree_method,
        "n_jobs": xgb_cfg.n_jobs,
        "eval_metric": "mae",
    }
    sig = inspect.signature(xgb.XGBRegressor.__init__)
    if "early_stopping_rounds" in sig.parameters and xgb_cfg.early_stopping_rounds > 0:
        kwargs["early_stopping_rounds"] = xgb_cfg.early_stopping_rounds
    return xgb.XGBRegressor(**kwargs)


def predict_on_feature_tensor(
    model: xgb.XGBRegressor,
    feature_tensor: np.ndarray,
    chunk_timestamps: int = 2048,
) -> np.ndarray:
    """Predict over (T_slice, N, F) in timestamp chunks, returning (T_slice, N) float32."""
    n_t, n_s, n_f = feature_tensor.shape
    preds = np.empty((n_t, n_s), dtype=np.float32)
    for start in range(0, n_t, chunk_timestamps):
        stop = min(n_t, start + chunk_timestamps)
        flat = feature_tensor[start:stop].reshape(-1, n_f)
        chunk_pred = model.predict(flat).astype(np.float32)
        preds[start:stop] = chunk_pred.reshape(stop - start, n_s)
    return preds


def compute_sensor_wise_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensor_ids: Sequence[str],
    zero_is_missing: bool = True,
) -> Dict[str, Any]:
    """Compute per-sensor MAE distribution and top/worst performing sensors."""
    n_s = len(sensor_ids)
    sensor_maes: List[Tuple[str, float, int]] = []
    for s_idx in range(n_s):
        yt = y_true[:, s_idx]
        yp = y_pred[:, s_idx]
        valid = np.isfinite(yt) & np.isfinite(yp)
        if zero_is_missing:
            valid &= yt > 0.0
        if np.any(valid):
            mae = float(np.mean(np.abs(yp[valid] - yt[valid])))
            sensor_maes.append((str(sensor_ids[s_idx]), round(mae, 4), int(valid.sum())))

    if not sensor_maes:
        return {"evaluated_sensors": 0}

    vals = np.asarray([item[1] for item in sensor_maes], dtype=np.float64)
    ordered = sorted(sensor_maes, key=lambda item: item[1])
    return {
        "evaluated_sensors": len(sensor_maes),
        "mae_min": round(float(np.min(vals)), 4),
        "mae_median": round(float(np.median(vals)), 4),
        "mae_mean": round(float(np.mean(vals)), 4),
        "mae_p90": round(float(np.percentile(vals, 90)), 4),
        "mae_max": round(float(np.max(vals)), 4),
        "best_5_sensors": [{"sensor_id": s, "mae": m, "samples": n} for s, m, n in ordered[:5]],
        "worst_5_sensors": [{"sensor_id": s, "mae": m, "samples": n} for s, m, n in ordered[-5:]],
    }


def extract_feature_importances(model: xgb.XGBRegressor) -> List[Dict[str, Any]]:
    """Return sorted feature importances mapped to XGBOOST_FEATURE_NAMES."""
    raw_imp = getattr(model, "feature_importances_", None)
    if raw_imp is None:
        return []
    pairs = [
        {"feature": fname, "importance": round(float(val), 6)}
        for fname, val in zip(XGBOOST_FEATURE_NAMES, raw_imp)
    ]
    pairs.sort(key=lambda item: item["importance"], reverse=True)
    return pairs


def save_xgboost_model(model: xgb.XGBRegressor, path: Path) -> Path:
    """Serialize an XGBRegressor model cleanly to .ubj format."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(target)
    return target


def load_xgboost_model(path: Path) -> xgb.XGBRegressor:
    """Load a serialized XGBRegressor model from .ubj/.json file."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"XGBoost model file not found: {target}")
    model = xgb.XGBRegressor()
    model.load_model(target)
    return model


def train_and_evaluate_xgboost_for_dataset(
    panel: DatasetPanel,
    splits: SplitBoundaries,
    scaler_params: Dict[str, Dict[str, float]],
    forecast_cfg: ForecastingConfig,
    spec: DatasetForecastSpec,
    xgb_cfg: XGBoostForecastConfig,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Train and evaluate XGBoost models across all configured horizons for one dataset."""
    if not scaler_params:
        scaler_params = fit_train_scaler(
            panel.data,
            panel.feature_names,
            train_end=splits.train_end,
            zero_is_missing=spec.zero_is_missing,
        )

    x_train_tensor = build_feature_matrix_for_slice(
        panel, 0, splits.train_end, scaler_params, zero_is_missing=spec.zero_is_missing
    )
    x_val_tensor = build_feature_matrix_for_slice(
        panel, splits.train_end, splits.val_end, scaler_params, zero_is_missing=spec.zero_is_missing
    )
    x_test_tensor = build_feature_matrix_for_slice(
        panel, splits.val_end, splits.total_timestamps, scaler_params, zero_is_missing=spec.zero_is_missing
    )

    dataset_dir = xgb_cfg.models_dir / panel.dataset_id
    if save_artifacts:
        dataset_dir.mkdir(parents=True, exist_ok=True)

    horizons_metrics: Dict[str, Any] = {}
    training_runs: Dict[str, Any] = {}
    model_paths: Dict[str, str] = {}

    for horizon in forecast_cfg.horizons_minutes:
        steps = spec.horizon_to_steps(horizon)
        y_train_grid = _split_targets_strict(
            panel, 0, splits.train_end, horizon, zero_is_missing=spec.zero_is_missing
        )
        y_val_grid = _split_targets_strict(
            panel, splits.train_end, splits.val_end, horizon, zero_is_missing=spec.zero_is_missing
        )
        y_test_grid = _split_targets_strict(
            panel, splits.val_end, splits.total_timestamps, horizon, zero_is_missing=spec.zero_is_missing
        )

        x_tr, y_tr = _flatten_valid_samples(
            x_train_tensor,
            y_train_grid,
            zero_is_missing=spec.zero_is_missing,
            max_samples=xgb_cfg.max_train_samples,
        )
        x_va, y_va = _flatten_valid_samples(
            x_val_tensor,
            y_val_grid,
            zero_is_missing=spec.zero_is_missing,
            max_samples=None,
        )
        if len(y_tr) == 0 or len(y_va) == 0:
            raise ValueError(
                f"Insufficient valid training/validation targets for '{panel.dataset_id}' at {horizon}m."
            )

        model = _create_xgb_regressor(xgb_cfg)
        fit_kwargs: Dict[str, Any] = {"verbose": False}
        if "early_stopping_rounds" in model.get_params():
            fit_kwargs["eval_set"] = [(x_va, y_va)]
        model.fit(x_tr, y_tr, **fit_kwargs)

        val_preds = predict_on_feature_tensor(model, x_val_tensor)
        test_preds = predict_on_feature_tensor(model, x_test_tensor)

        val_metrics = compute_forecast_metrics(
            y_val_grid, val_preds, zero_is_missing=spec.zero_is_missing
        )
        test_metrics = compute_forecast_metrics(
            y_test_grid, test_preds, zero_is_missing=spec.zero_is_missing
        )
        sensor_summary = compute_sensor_wise_summary(
            y_test_grid, test_preds, panel.sensor_ids, zero_is_missing=spec.zero_is_missing
        )
        importances = extract_feature_importances(model)

        best_iter = getattr(model, "best_iteration", None)
        h_key = f"{horizon}min"
        horizons_metrics[h_key] = {
            "horizon_minutes": horizon,
            "horizon_steps": steps,
            "val": asdict(val_metrics),
            "test": asdict(test_metrics),
            "sensor_wise_test": sensor_summary,
            "feature_importances": importances,
        }
        training_runs[h_key] = {
            "train_samples_used": int(len(y_tr)),
            "val_samples_used": int(len(y_va)),
            "best_iteration": int(best_iter) if best_iter is not None else None,
            "n_estimators_configured": xgb_cfg.n_estimators,
        }

        if save_artifacts:
            m_path = save_xgboost_model(model, dataset_dir / f"xgb_horizon_{horizon}min.ubj")
            model_paths[h_key] = str(m_path)

        logger.info(
            "XGBoost '%s' [%s]: test MAE=%.4f, RMSE=%.4f, MAPE=%.4f%%, best_iter=%s",
            panel.dataset_id,
            h_key,
            test_metrics.mae,
            test_metrics.rmse,
            test_metrics.mape_pct or 0.0,
            best_iter,
        )
        del x_tr, y_tr, x_va, y_va, model
        gc.collect()

    result_payload: Dict[str, Any] = {
        "dataset_id": panel.dataset_id,
        "source_dataset": panel.source_dataset,
        "xgboost_version": xgb.__version__,
        "num_sensors": len(panel.sensor_ids),
        "feature_names": list(XGBOOST_FEATURE_NAMES),
        "horizons": horizons_metrics,
        "training_runs": training_runs,
        "model_paths": model_paths,
    }

    if save_artifacts:
        (dataset_dir / "feature_list.json").write_text(
            json.dumps(list(XGBOOST_FEATURE_NAMES), indent=2), encoding="utf-8"
        )
        (dataset_dir / "model_config.json").write_text(
            json.dumps(asdict(xgb_cfg), indent=2, default=str), encoding="utf-8"
        )
        (dataset_dir / "preprocessing_metadata.json").write_text(
            json.dumps(
                {
                    "dataset_id": panel.dataset_id,
                    "zero_is_missing": spec.zero_is_missing,
                    "scaler_params": scaler_params,
                    "scaled_speed_features": sorted(_SCALED_SPEED_FEATURES),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (dataset_dir / "training_metadata.json").write_text(
            json.dumps(
                {
                    "dataset_id": panel.dataset_id,
                    "xgboost_version": xgb.__version__,
                    "random_state": xgb_cfg.random_state,
                    "max_train_samples": xgb_cfg.max_train_samples,
                    "training_runs": training_runs,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (dataset_dir / "evaluation_metrics.json").write_text(
            json.dumps(result_payload, indent=2), encoding="utf-8"
        )

    return result_payload
