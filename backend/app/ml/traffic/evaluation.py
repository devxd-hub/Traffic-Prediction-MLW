"""Unified, leakage-free forecast model evaluation and error analysis (A22).

Evaluates A18 Baselines (Persistence, Historical Mean, Seasonal Naive 24h),
A19 XGBoost, and A20 LSTM on the exact same aligned test observations, while
reporting A21 Graph WaveNet as BLOCKED when road-sensor alignment is missing.
"""

from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .baselines import (
    compute_forecast_metrics,
    fit_historical_mean,
    predict_historical_mean,
    predict_persistence,
    predict_seasonal_naive,
)
from .forecasting_config import DatasetForecastSpec, ForecastingConfig
from .forecasting_data import DatasetPanel, SplitBoundaries, build_horizon_targets, load_prepared_splits
from .graph_readiness import audit_graph_forecasting_readiness
from .lstm_model import (
    DEFAULT_LSTM_MODELS_DIR,
    LSTMForecastConfig,
    build_lstm_feature_grid,
    load_lstm_model,
    predict_lstm_on_grid,
)
from .xgboost_model import (
    DEFAULT_XGBOOST_MODELS_DIR,
    XGBoostForecastConfig,
    build_feature_matrix_for_slice,
    load_xgboost_model,
    predict_on_feature_tensor,
)

logger = logging.getLogger("roadguard.traffic.evaluation")


def _validate_prediction_array(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    if not isinstance(y_true, np.ndarray) or not isinstance(y_pred, np.ndarray):
        raise TypeError("y_true and y_pred must be NumPy arrays.")
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Prediction shape {y_pred.shape} does not match y_true shape {y_true.shape}.")


def compute_sensor_wise_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensor_ids: Sequence[str],
    zero_is_missing: bool = True,
) -> Dict[str, Any]:
    """Compute per-sensor MAE and RMSE distribution and flag low-coverage sensors."""
    _validate_prediction_array(y_true, y_pred)
    if y_true.ndim != 2 or y_true.shape[1] != len(sensor_ids):
        raise ValueError("y_true must have shape (T, len(sensor_ids)).")

    rows: List[Dict[str, Any]] = []
    low_coverage: List[str] = []
    n_t = y_true.shape[0]

    for s_idx, sid in enumerate(sensor_ids):
        yt = y_true[:, s_idx]
        yp = y_pred[:, s_idx]
        valid = np.isfinite(yt) & np.isfinite(yp)
        if zero_is_missing:
            valid &= yt > 0.0
        else:
            valid &= yt >= 0.0

        valid_cnt = int(valid.sum())
        coverage_pct = (valid_cnt / n_t * 100.0) if n_t > 0 else 0.0
        if coverage_pct < 50.0:
            low_coverage.append(str(sid))

        if valid_cnt > 0:
            err = yp[valid].astype(np.float64) - yt[valid].astype(np.float64)
            mae = float(np.mean(np.abs(err)))
            rmse = float(np.sqrt(np.mean(err ** 2)))
            rows.append(
                {
                    "sensor_id": str(sid),
                    "mae": round(mae, 4),
                    "rmse": round(rmse, 4),
                    "valid_samples": valid_cnt,
                    "missing_samples": int(n_t - valid_cnt),
                    "coverage_pct": round(coverage_pct, 2),
                }
            )

    if not rows:
        return {"evaluated_sensors": 0, "low_coverage_sensors": low_coverage}

    maes = np.asarray([r["mae"] for r in rows], dtype=np.float64)
    rmses = np.asarray([r["rmse"] for r in rows], dtype=np.float64)
    ordered = sorted(rows, key=lambda r: r["mae"])

    return {
        "evaluated_sensors": len(rows),
        "low_coverage_sensors_count": len(low_coverage),
        "low_coverage_sensors": low_coverage[:20],
        "mae_distribution": {
            "min": round(float(np.min(maes)), 4),
            "p10": round(float(np.percentile(maes, 10)), 4),
            "median": round(float(np.median(maes)), 4),
            "mean": round(float(np.mean(maes)), 4),
            "p90": round(float(np.percentile(maes, 90)), 4),
            "max": round(float(np.max(maes)), 4),
        },
        "rmse_distribution": {
            "min": round(float(np.min(rmses)), 4),
            "median": round(float(np.median(rmses)), 4),
            "mean": round(float(np.mean(rmses)), 4),
            "p90": round(float(np.percentile(rmses, 90)), 4),
            "max": round(float(np.max(rmses)), 4),
        },
        "best_5_sensors": ordered[:5],
        "worst_5_sensors": ordered[-5:],
    }


def compute_error_breakdown(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    origin_speed: np.ndarray,
    timestamps: pd.DatetimeIndex,
    zero_is_missing: bool = True,
) -> Dict[str, Any]:
    """Analyze forecast errors by traffic regime, time-of-day, weekend, and origin dropout."""
    _validate_prediction_array(y_true, y_pred)
    if origin_speed.shape != y_true.shape:
        raise ValueError("origin_speed must match y_true shape.")
    if len(timestamps) != y_true.shape[0]:
        raise ValueError("timestamps length must match y_true.shape[0].")

    valid_base = np.isfinite(y_true) & np.isfinite(y_pred)
    if zero_is_missing:
        valid_base &= y_true > 0.0
    else:
        valid_base &= y_true >= 0.0

    def _slice_stats(mask_2d: np.ndarray) -> Dict[str, Any]:
        combined = valid_base & mask_2d
        cnt = int(combined.sum())
        if cnt == 0:
            return {"mae": None, "rmse": None, "samples": 0}
        err = y_pred[combined].astype(np.float64) - y_true[combined].astype(np.float64)
        return {
            "mae": round(float(np.mean(np.abs(err))), 4),
            "rmse": round(float(np.sqrt(np.mean(err ** 2))), 4),
            "samples": cnt,
        }

    hours = timestamps.hour.to_numpy()
    dow = timestamps.dayofweek.to_numpy()
    is_rush = (((hours >= 7) & (hours <= 10)) | ((hours >= 16) & (hours <= 19)))[:, np.newaxis]
    is_weekend = (dow >= 5)[:, np.newaxis]
    n_s = y_true.shape[1]
    rush_2d = np.repeat(is_rush, n_s, axis=1)
    weekend_2d = np.repeat(is_weekend, n_s, axis=1)

    origin_zero = (origin_speed == 0.0) | (~np.isfinite(origin_speed))

    return {
        "by_traffic_regime": {
            "congested_lt_35mph": _slice_stats(y_true < 35.0),
            "moderate_35_to_55mph": _slice_stats((y_true >= 35.0) & (y_true < 55.0)),
            "free_flow_ge_55mph": _slice_stats(y_true >= 55.0),
        },
        "by_time_period": {
            "rush_hour": _slice_stats(rush_2d),
            "off_peak": _slice_stats(~rush_2d),
            "weekend": _slice_stats(weekend_2d),
            "weekday": _slice_stats(~weekend_2d),
        },
        "by_origin_data_quality": {
            "origin_valid_nonzero": _slice_stats(~origin_zero),
            "origin_zero_dropout": _slice_stats(origin_zero),
        },
    }


def _file_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return round(path.stat().st_size / (1024 * 1024), 4)


def evaluate_dataset_aligned(
    panel: DatasetPanel,
    splits: SplitBoundaries,
    scaler_params: Dict[str, Dict[str, float]],
    forecast_cfg: ForecastingConfig,
    spec: DatasetForecastSpec,
    xgb_models_dir: Path = DEFAULT_XGBOOST_MODELS_DIR,
    lstm_models_dir: Path = DEFAULT_LSTM_MODELS_DIR,
) -> Dict[str, Any]:
    """Evaluate all implemented models on the identical aligned test origins [val_end + L - 1 .. T)."""
    warm_offset = forecast_cfg.history_window_steps - 1
    eval_start = splits.val_end + warm_offset
    eval_end = splits.total_timestamps
    if eval_start >= eval_end:
        raise ValueError(
            f"Test split too short ({eval_end - splits.val_end} steps) for history_window={forecast_cfg.history_window_steps}."
        )

    speed_mat = panel.data[:, :, panel.speed_index]
    train_means = fit_historical_mean(
        speed_mat, train_end=splits.train_end, zero_is_missing=spec.zero_is_missing
    )
    eval_timestamps = panel.timestamps[eval_start:eval_end]
    eval_origin_speed = speed_mat[eval_start:eval_end]
    num_origins = eval_end - eval_start

    # 1. Baseline predictions (Persistence, Historical Mean)
    t0 = time.perf_counter()
    pers_preds = predict_persistence(
        speed_mat,
        start_idx=eval_start,
        end_idx=eval_end,
        history_window_steps=forecast_cfg.history_window_steps,
        zero_is_missing=spec.zero_is_missing,
        fallback_means=train_means,
    )
    pers_infer_sec = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    hmean_preds = predict_historical_mean(train_means, num_origins=num_origins)
    hmean_infer_sec = round(time.perf_counter() - t0, 4)

    # 2. XGBoost test feature tensor
    xgb_ds_dir = Path(xgb_models_dir) / panel.dataset_id
    xgb_pre_path = xgb_ds_dir / "preprocessing_metadata.json"
    xgb_scaler = (
        json.loads(xgb_pre_path.read_text(encoding="utf-8"))["scaler_params"]
        if xgb_pre_path.exists()
        else scaler_params
    )
    x_test_xgb = build_feature_matrix_for_slice(
        panel, eval_start, eval_end, xgb_scaler, zero_is_missing=spec.zero_is_missing
    )

    # 3. LSTM multi-horizon predictions (evaluated on full test slice from val_end, sliced at warm_offset:)
    lstm_ds_dir = Path(lstm_models_dir) / panel.dataset_id
    lstm_ckpt = lstm_ds_dir / "lstm_multihorizon.keras"
    lstm_pred_grid = None
    lstm_infer_sec = None
    lstm_size_mb = _file_size_mb(lstm_ckpt)
    if lstm_ckpt.exists():
        lstm_scale_path = lstm_ds_dir / "scaling_parameters.json"
        if lstm_scale_path.exists():
            l_meta = json.loads(lstm_scale_path.read_text(encoding="utf-8"))
            l_scaler = l_meta["scaler_params"]
            l_means = np.asarray(l_meta["train_sensor_means"], dtype=np.float32)
        else:
            l_scaler = scaler_params
            l_means = train_means
        test_grid = build_lstm_feature_grid(
            panel,
            splits.val_end,
            splits.total_timestamps,
            l_scaler,
            l_means,
            zero_is_missing=spec.zero_is_missing,
        )
        lstm_model = load_lstm_model(lstm_ckpt)
        full_lstm_pred, lstm_infer_sec = predict_lstm_on_grid(
            lstm_model,
            test_grid,
            history_window_steps=forecast_cfg.history_window_steps,
            num_horizons=len(forecast_cfg.horizons_minutes),
        )
        lstm_pred_grid = full_lstm_pred[warm_offset:]

    comparison_rows: List[Dict[str, Any]] = []
    horizon_details: Dict[str, Any] = {}

    for h_i, horizon in enumerate(forecast_cfg.horizons_minutes):
        h_key = f"{horizon}min"
        y_all, _ = build_horizon_targets(
            panel.timestamps, speed_mat, horizon_minutes=horizon, zero_is_missing=spec.zero_is_missing
        )
        y_eval = y_all[eval_start:eval_end].copy()
        delta = pd.Timedelta(minutes=horizon)
        split_end_ts = panel.timestamps[eval_end - 1]
        for offset in range(num_origins):
            if eval_timestamps[offset] + delta > split_end_ts:
                y_eval[offset, :] = np.nan

        t0 = time.perf_counter()
        seas_preds, _ = predict_seasonal_naive(
            panel.timestamps,
            speed_mat,
            start_idx=eval_start,
            end_idx=eval_end,
            horizon_minutes=horizon,
            seasonal_period_minutes=spec.seasonal_period_minutes,
            zero_is_missing=spec.zero_is_missing,
            fallback_means=train_means,
        )
        seas_infer_sec = round(time.perf_counter() - t0, 4)

        model_preds: List[Tuple[str, np.ndarray, Optional[float], float]] = [
            ("Persistence", pers_preds, pers_infer_sec, 0.0),
            ("Historical Mean", hmean_preds, hmean_infer_sec, 0.0),
            ("Seasonal Naive (24h)", seas_preds, seas_infer_sec, 0.0),
        ]

        xgb_model_path = xgb_ds_dir / f"xgb_horizon_{horizon}min.ubj"
        if xgb_model_path.exists():
            xgb_model = load_xgboost_model(xgb_model_path)
            t0 = time.perf_counter()
            xgb_preds = predict_on_feature_tensor(xgb_model, x_test_xgb)
            xgb_infer_sec = round(time.perf_counter() - t0, 4)
            model_preds.append(("XGBoost", xgb_preds, xgb_infer_sec, _file_size_mb(xgb_model_path)))

        if lstm_pred_grid is not None:
            model_preds.append(
                ("LSTM (Multi-Horizon)", lstm_pred_grid[:, :, h_i], lstm_infer_sec, lstm_size_mb)
            )

        per_model_analysis: Dict[str, Any] = {}
        for model_name, preds, infer_sec, size_mb in model_preds:
            metrics = compute_forecast_metrics(
                y_eval, preds, zero_is_missing=spec.zero_is_missing
            )
            sensor_stats = compute_sensor_wise_metrics(
                y_eval, preds, panel.sensor_ids, zero_is_missing=spec.zero_is_missing
            )
            breakdown = compute_error_breakdown(
                y_eval,
                preds,
                eval_origin_speed,
                eval_timestamps,
                zero_is_missing=spec.zero_is_missing,
            )
            comparison_rows.append(
                {
                    "Model": model_name,
                    "Dataset": panel.source_dataset,
                    "Dataset_ID": panel.dataset_id,
                    "Horizon": h_key,
                    "MAE": metrics.mae,
                    "RMSE": metrics.rmse,
                    "MAPE_pct": metrics.mape_pct,
                    "sMAPE_pct": metrics.smape_pct,
                    "Evaluated_Samples": metrics.evaluated_count,
                    "Masked_Samples": metrics.masked_count,
                    "Inference_Sec": infer_sec,
                    "Artifact_MB": size_mb,
                }
            )
            per_model_analysis[model_name] = {
                "metrics": asdict(metrics),
                "sensor_wise": sensor_stats,
                "error_breakdown": breakdown,
                "inference_sec": infer_sec,
                "artifact_mb": size_mb,
            }

        best_mae = min(per_model_analysis.items(), key=lambda kv: kv[1]["metrics"]["mae"])
        best_rmse = min(per_model_analysis.items(), key=lambda kv: kv[1]["metrics"]["rmse"])
        horizon_details[h_key] = {
            "best_by_mae": best_mae[0],
            "best_by_rmse": best_rmse[0],
            "models": per_model_analysis,
        }

    return {
        "dataset_id": panel.dataset_id,
        "source_dataset": panel.source_dataset,
        "aligned_test_period": {
            "start": str(eval_timestamps[0]),
            "end": str(eval_timestamps[-1]),
            "timestamps": num_origins,
            "warm_up_skipped_steps": warm_offset,
        },
        "comparison_rows": comparison_rows,
        "horizons": horizon_details,
    }


def run_unified_model_evaluation(
    forecast_cfg: Optional[ForecastingConfig] = None,
    xgb_models_dir: Path = DEFAULT_XGBOOST_MODELS_DIR,
    lstm_models_dir: Path = DEFAULT_LSTM_MODELS_DIR,
) -> Dict[str, Any]:
    """Run consistent aligned A22 evaluation across all datasets and implemented models."""
    cfg = forecast_cfg or ForecastingConfig()
    graph_audit = audit_graph_forecasting_readiness()

    all_rows: List[Dict[str, Any]] = []
    datasets_out: Dict[str, Any] = {}

    for dataset_id, spec in cfg.dataset_specs.items():
        panel, splits, scaler_params = load_prepared_splits(dataset_id, cfg)
        ds_eval = evaluate_dataset_aligned(
            panel=panel,
            splits=splits,
            scaler_params=scaler_params,
            forecast_cfg=cfg,
            spec=spec,
            xgb_models_dir=xgb_models_dir,
            lstm_models_dir=lstm_models_dir,
        )
        datasets_out[dataset_id] = ds_eval
        all_rows.extend(ds_eval["comparison_rows"])

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_policy": {
            "target_variable": cfg.target_column,
            "unit": cfg.target_unit,
            "missing_value_policy": "0.0 loop-detector dropouts and NaN targets excluded identically across all models (y_true > 0.0).",
            "alignment_note": (
                "All models are evaluated on identical test origins [val_end + 11 .. T) so LSTM's "
                "60-minute history window stays strictly inside the test split without val leakage."
            ),
        },
        "graph_model_status": {
            "model": "Graph WaveNet (A21)",
            "status": graph_audit.status,
            "blocking_reasons": graph_audit.blocking_reasons,
        },
        "comparison_rows": all_rows,
        "datasets": datasets_out,
    }
