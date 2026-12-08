"""Baseline traffic forecasting models and evaluation metrics (A18).

Implements three leakage-free statistical baselines:
1. Persistence: predicts the latest valid observed speed at or before origin t.
2. Historical Mean: predicts the per-sensor mean speed fitted strictly on train split.
3. Seasonal Naive (24h daily): predicts the observation at (target_ts - 24h), strictly
   in the past relative to origin t for horizons < 24h.
"""

from dataclasses import asdict, dataclass
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .forecasting_config import DatasetForecastSpec, ForecastingConfig
from .forecasting_data import DatasetPanel, SplitBoundaries, build_horizon_targets

logger = logging.getLogger("roadguard.traffic.baselines")


@dataclass(frozen=True)
class ForecastMetrics:
    """Standard error metrics for continuous traffic speed forecasting."""

    mae: float
    rmse: float
    mape_pct: Optional[float]
    smape_pct: Optional[float]
    evaluated_count: int
    masked_count: int


def compute_forecast_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    zero_is_missing: bool = True,
) -> ForecastMetrics:
    """Compute MAE, RMSE, MAPE (positive targets only), and sMAPE."""
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true={y_true.shape}, y_pred={y_pred.shape}.")

    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if zero_is_missing:
        valid &= y_true > 0.0
    else:
        valid &= y_true >= 0.0

    eval_count = int(valid.sum())
    masked_count = int(y_true.size - eval_count)
    if eval_count == 0:
        return ForecastMetrics(
            mae=float("nan"),
            rmse=float("nan"),
            mape_pct=None,
            smape_pct=None,
            evaluated_count=0,
            masked_count=masked_count,
        )

    yt = y_true[valid].astype(np.float64)
    yp = y_pred[valid].astype(np.float64)
    err = yp - yt
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    pos_mask = yt > 0.0
    mape_pct = float(np.mean(abs_err[pos_mask] / yt[pos_mask]) * 100.0) if np.any(pos_mask) else None

    denom = np.abs(yt) + np.abs(yp)
    smape_mask = denom > 0.0
    smape_pct = (
        float(np.mean((2.0 * abs_err[smape_mask]) / denom[smape_mask]) * 100.0)
        if np.any(smape_mask)
        else None
    )

    return ForecastMetrics(
        mae=round(mae, 4),
        rmse=round(rmse, 4),
        mape_pct=round(mape_pct, 4) if mape_pct is not None else None,
        smape_pct=round(smape_pct, 4) if smape_pct is not None else None,
        evaluated_count=eval_count,
        masked_count=masked_count,
    )


def fit_historical_mean(
    speed_matrix: np.ndarray,
    train_end: int,
    zero_is_missing: bool = True,
) -> np.ndarray:
    """Compute per-sensor mean speed strictly on the training split [0:train_end)."""
    train_speed = speed_matrix[:train_end].astype(np.float64)
    valid = np.isfinite(train_speed)
    if zero_is_missing:
        valid &= train_speed > 0.0

    global_valid = train_speed[valid]
    global_mean = float(np.mean(global_valid)) if global_valid.size else 0.0

    n_sensors = speed_matrix.shape[1]
    sensor_means = np.full(n_sensors, global_mean, dtype=np.float32)
    for s in range(n_sensors):
        col_vals = train_speed[:, s]
        col_mask = valid[:, s]
        if np.any(col_mask):
            sensor_means[s] = np.float32(np.mean(col_vals[col_mask]))
    return sensor_means


def predict_persistence(
    speed_matrix: np.ndarray,
    start_idx: int,
    end_idx: int,
    history_window_steps: int = 12,
    zero_is_missing: bool = True,
    fallback_means: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Predict the latest observed speed at origin t for each t in [start_idx, end_idx).

    If `zero_is_missing=True` and speed[t] is 0.0 or NaN, carries forward the latest
    positive observation within the past `history_window_steps` window, falling back
    to `fallback_means` if provided.
    """
    n_t = end_idx - start_idx
    n_s = speed_matrix.shape[1]
    preds = speed_matrix[start_idx:end_idx].astype(np.float32, copy=True)

    for offset in range(n_t):
        t = start_idx + offset
        row = preds[offset]
        bad = ~np.isfinite(row)
        if zero_is_missing:
            bad |= row <= 0.0
        if not np.any(bad):
            continue

        # Search backward within [max(0, t - history_window_steps + 1) .. t - 1]
        win_start = max(0, t - history_window_steps + 1)
        for s_idx in np.where(bad)[0]:
            found = False
            for back_t in range(t - 1, win_start - 1, -1):
                cand = float(speed_matrix[back_t, s_idx])
                if np.isfinite(cand) and (not zero_is_missing or cand > 0.0):
                    row[s_idx] = np.float32(cand)
                    found = True
                    break
            if not found and fallback_means is not None:
                row[s_idx] = fallback_means[s_idx]

    return preds


def predict_historical_mean(
    sensor_means: np.ndarray,
    num_origins: int,
) -> np.ndarray:
    """Broadcast train-fitted per-sensor historical mean across `num_origins` timestamps."""
    return np.repeat(sensor_means[np.newaxis, :], num_origins, axis=0).astype(np.float32)


def predict_seasonal_naive(
    timestamps: pd.DatetimeIndex,
    speed_matrix: np.ndarray,
    start_idx: int,
    end_idx: int,
    horizon_minutes: int,
    seasonal_period_minutes: int = 1440,
    zero_is_missing: bool = True,
    fallback_means: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int]:
    """Predict target(t + H) using observation at (t + H - seasonal_period_minutes).

    Strictly non-leaking when `horizon_minutes <= seasonal_period_minutes` (e.g. H<=60m,
    seasonal=1440m). Returns (predictions, fallback_count).
    """
    if horizon_minutes > seasonal_period_minutes:
        raise ValueError(
            f"horizon_minutes ({horizon_minutes}) must be <= seasonal_period_minutes "
            f"({seasonal_period_minutes}) to prevent temporal leakage."
        )

    ts_to_row = {ts: idx for idx, ts in enumerate(timestamps)}
    delta_target = pd.Timedelta(minutes=horizon_minutes)
    delta_season = pd.Timedelta(minutes=seasonal_period_minutes)

    n_t = end_idx - start_idx
    n_s = speed_matrix.shape[1]
    preds = np.full((n_t, n_s), np.nan, dtype=np.float32)
    fallback_count = 0

    for offset in range(n_t):
        t = start_idx + offset
        seasonal_ts = timestamps[t] + delta_target - delta_season
        ref_row = ts_to_row.get(seasonal_ts)
        if ref_row is not None:
            vals = speed_matrix[ref_row, :].astype(np.float32, copy=True)
            invalid = ~np.isfinite(vals)
            if zero_is_missing:
                invalid |= vals <= 0.0
            if np.any(invalid) and fallback_means is not None:
                fallback_count += int(invalid.sum())
                vals[invalid] = fallback_means[invalid]
            preds[offset, :] = vals
        elif fallback_means is not None:
            fallback_count += n_s
            preds[offset, :] = fallback_means

    return preds, fallback_count


def evaluate_baselines_for_dataset(
    panel: DatasetPanel,
    splits: SplitBoundaries,
    config: ForecastingConfig,
    spec: DatasetForecastSpec,
    eval_split: str = "test",
) -> Dict[str, Any]:
    """Evaluate Persistence, Historical Mean, and Seasonal-Naive baselines across all horizons."""
    if eval_split == "val":
        start_idx, end_idx = splits.train_end, splits.val_end
    elif eval_split == "test":
        start_idx, end_idx = splits.val_end, splits.total_timestamps
    else:
        raise ValueError(f"eval_split must be 'val' or 'test', got '{eval_split}'.")

    speed_mat = panel.data[:, :, panel.speed_index]
    train_means = fit_historical_mean(
        speed_mat, train_end=splits.train_end, zero_is_missing=spec.zero_is_missing
    )

    num_origins = end_idx - start_idx
    persistence_preds = predict_persistence(
        speed_mat,
        start_idx=start_idx,
        end_idx=end_idx,
        history_window_steps=config.history_window_steps,
        zero_is_missing=spec.zero_is_missing,
        fallback_means=train_means,
    )
    mean_preds = predict_historical_mean(train_means, num_origins=num_origins)

    horizons_output: Dict[str, Any] = {}
    for horizon in config.horizons_minutes:
        steps = spec.horizon_to_steps(horizon)
        y_all, _ = build_horizon_targets(
            panel.timestamps,
            speed_mat,
            horizon_minutes=horizon,
            zero_is_missing=spec.zero_is_missing,
        )
        # Keep targets strictly inside [start_idx, end_idx) so split boundary is never crossed
        y_eval = y_all[start_idx:end_idx].copy()
        delta = pd.Timedelta(minutes=horizon)
        split_end_ts = panel.timestamps[end_idx - 1]
        for offset in range(num_origins):
            if panel.timestamps[start_idx + offset] + delta > split_end_ts:
                y_eval[offset, :] = np.nan

        seasonal_preds, seasonal_fallbacks = predict_seasonal_naive(
            timestamps=panel.timestamps,
            speed_matrix=speed_mat,
            start_idx=start_idx,
            end_idx=end_idx,
            horizon_minutes=horizon,
            seasonal_period_minutes=spec.seasonal_period_minutes,
            zero_is_missing=spec.zero_is_missing,
            fallback_means=train_means,
        )

        horizons_output[f"{horizon}min"] = {
            "horizon_minutes": horizon,
            "horizon_steps": steps,
            "persistence": asdict(
                compute_forecast_metrics(y_eval, persistence_preds, zero_is_missing=spec.zero_is_missing)
            ),
            "historical_mean": asdict(
                compute_forecast_metrics(y_eval, mean_preds, zero_is_missing=spec.zero_is_missing)
            ),
            "seasonal_naive_24h": {
                **asdict(
                    compute_forecast_metrics(y_eval, seasonal_preds, zero_is_missing=spec.zero_is_missing)
                ),
                "fallback_substitutions": seasonal_fallbacks,
            },
        }

    return {
        "dataset_id": panel.dataset_id,
        "source_dataset": panel.source_dataset,
        "eval_split": eval_split,
        "eval_timestamps": num_origins,
        "num_sensors": len(panel.sensor_ids),
        "sampling_interval_minutes": spec.sampling_interval_minutes,
        "unit": spec.unit,
        "horizons": horizons_output,
    }
