"""Sequential LSTM multi-horizon traffic forecasting model (A20).

Architecture:
- Multi-output sequence-to-vector LSTM predicting [15min, 30min, 60min] simultaneously.
- Input tensor shape: (batch_size, history_window_steps, 11)
- Output tensor shape: (batch_size, len(horizons_minutes))  # (batch_size, 3)

Uses TensorFlow/Keras (already installed in the environment) with KERAS_HOME routed
to a safe temporary directory when not explicitly configured.
"""

from dataclasses import asdict, dataclass
import gc
import json
import logging
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .baselines import compute_forecast_metrics, fit_historical_mean
from .forecasting_config import PROJECT_ROOT, DatasetForecastSpec, ForecastingConfig
from .forecasting_data import DatasetPanel, SplitBoundaries, build_horizon_targets, fit_train_scaler

logger = logging.getLogger("roadguard.traffic.lstm_model")

DEFAULT_LSTM_MODELS_DIR = PROJECT_ROOT / "models" / "traffic" / "lstm"

LSTM_FEATURE_NAMES: Tuple[str, ...] = (
    "traffic_speed_scaled",
    "speed_change_scaled",
    "speed_rolling_std_scaled",
    "sensor_baseline_scaled",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "is_weekend",
    "is_rush_hour",
    "is_zero_dropout",
)


def _import_tf() -> Any:
    """Lazily import TensorFlow with safe KERAS_HOME fallback."""
    if "KERAS_HOME" not in os.environ:
        keras_dir = Path(tempfile.gettempdir()) / "roadguard_keras"
        keras_dir.mkdir(parents=True, exist_ok=True)
        os.environ["KERAS_HOME"] = str(keras_dir)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf  # type: ignore import-not-found

    return tf


@dataclass(frozen=True)
class LSTMForecastConfig:
    """Configuration for A20 sequential LSTM traffic forecasting."""

    history_window_steps: int = 12
    lstm_units_1: int = 64
    lstm_units_2: int = 32
    dense_units: int = 32
    dropout_rate: float = 0.15
    learning_rate: float = 1e-3
    batch_size: int = 512
    epochs: int = 12
    early_stopping_patience: int = 3
    random_state: int = 42
    max_train_sequences: Optional[int] = 150_000
    max_val_sequences: Optional[int] = 50_000
    eval_batch_size: int = 4096
    models_dir: Path = DEFAULT_LSTM_MODELS_DIR

    def __post_init__(self) -> None:
        if self.history_window_steps <= 0:
            raise ValueError("history_window_steps must be > 0.")
        if self.lstm_units_1 <= 0 or self.lstm_units_2 < 0:
            raise ValueError("lstm_units_1 must be > 0 and lstm_units_2 >= 0.")
        if not (0.0 <= self.dropout_rate < 1.0):
            raise ValueError("dropout_rate must be in [0.0, 1.0).")
        if self.learning_rate <= 0.0 or self.batch_size <= 0 or self.epochs <= 0:
            raise ValueError("learning_rate, batch_size, and epochs must be > 0.")
        object.__setattr__(self, "models_dir", Path(self.models_dir))


def build_lstm_feature_grid(
    panel: DatasetPanel,
    start_idx: int,
    end_idx: int,
    scaler_params: Dict[str, Dict[str, float]],
    train_sensor_means: np.ndarray,
    zero_is_missing: bool = True,
) -> np.ndarray:
    """Build NaN-free (T_slice, N, 11) feature grid strictly inside [start_idx, end_idx).

    Sensor speed dropouts (`0.0`) or NaNs are forward-filled within the same sensor's
    slice (with `train_sensor_means` fallback) and flagged in `is_zero_dropout`.
    """
    n_t = end_idx - start_idx
    n_s = len(panel.sensor_ids)
    feat_idx = {name: i for i, name in enumerate(panel.feature_names)}

    raw_speed = panel.data[start_idx:end_idx, :, panel.speed_index].astype(np.float32, copy=True)
    is_dropout = (~np.isfinite(raw_speed)) | ((raw_speed == 0.0) if zero_is_missing else (raw_speed < 0.0))

    # Forward-fill missing/dropout speeds per sensor strictly chronologically inside slice
    filled_speed = raw_speed.copy()
    for s in range(n_s):
        last_val = float(train_sensor_means[s])
        for t in range(n_t):
            if is_dropout[t, s]:
                filled_speed[t, s] = last_val
            else:
                last_val = float(filled_speed[t, s])

    sp_mean = np.float32(scaler_params.get("traffic_speed", {}).get("mean", 0.0))
    sp_std = np.float32(scaler_params.get("traffic_speed", {}).get("std", 1.0) or 1.0)
    speed_scaled = (filled_speed - sp_mean) / sp_std

    # Speed change inside slice (first row 0.0)
    speed_diff = np.zeros_like(filled_speed, dtype=np.float32)
    if n_t > 1:
        speed_diff[1:] = filled_speed[1:] - filled_speed[:-1]
    sc_mean = np.float32(scaler_params.get("speed_change", {}).get("mean", 0.0))
    sc_std = np.float32(scaler_params.get("speed_change", {}).get("std", 1.0) or 1.0)
    speed_change_scaled = (speed_diff - sc_mean) / sc_std

    # Rolling std (impute leading NaNs with 0.0 before scaling)
    raw_rstd = panel.data[start_idx:end_idx, :, feat_idx["speed_rolling_std"]].astype(np.float32, copy=True)
    raw_rstd = np.where(np.isfinite(raw_rstd), raw_rstd, 0.0)
    rs_mean = np.float32(scaler_params.get("speed_rolling_std", {}).get("mean", 0.0))
    rs_std = np.float32(scaler_params.get("speed_rolling_std", {}).get("std", 1.0) or 1.0)
    rstd_scaled = (raw_rstd - rs_mean) / rs_std

    baseline_scaled = np.repeat(
        ((train_sensor_means.astype(np.float32) - sp_mean) / sp_std)[np.newaxis, :],
        n_t,
        axis=0,
    )

    grid = np.empty((n_t, n_s, len(LSTM_FEATURE_NAMES)), dtype=np.float32)
    grid[:, :, 0] = speed_scaled
    grid[:, :, 1] = speed_change_scaled
    grid[:, :, 2] = rstd_scaled
    grid[:, :, 3] = baseline_scaled
    grid[:, :, 4] = panel.data[start_idx:end_idx, :, feat_idx["hour_sin"]]
    grid[:, :, 5] = panel.data[start_idx:end_idx, :, feat_idx["hour_cos"]]
    grid[:, :, 6] = panel.data[start_idx:end_idx, :, feat_idx["day_sin"]]
    grid[:, :, 7] = panel.data[start_idx:end_idx, :, feat_idx["day_cos"]]
    grid[:, :, 8] = panel.data[start_idx:end_idx, :, feat_idx["is_weekend"]]
    grid[:, :, 9] = panel.data[start_idx:end_idx, :, feat_idx["is_rush_hour"]]
    grid[:, :, 10] = is_dropout.astype(np.float32)

    if not np.all(np.isfinite(grid)):
        grid = np.nan_to_num(grid, nan=0.0, posinf=0.0, neginf=0.0)
    return grid


def build_multihorizon_targets_for_slice(
    panel: DatasetPanel,
    start_idx: int,
    end_idx: int,
    horizons_minutes: Sequence[int],
    zero_is_missing: bool = True,
) -> np.ndarray:
    """Build (T_slice, N, H) target grid strictly within [start_idx, end_idx)."""
    n_t = end_idx - start_idx
    n_s = len(panel.sensor_ids)
    n_h = len(horizons_minutes)
    speed_mat = panel.data[:, :, panel.speed_index]
    split_end_ts = panel.timestamps[end_idx - 1]

    targets = np.full((n_t, n_s, n_h), np.nan, dtype=np.float32)
    for h_i, horizon in enumerate(horizons_minutes):
        y_all, _ = build_horizon_targets(
            panel.timestamps,
            speed_mat,
            horizon_minutes=horizon,
            zero_is_missing=zero_is_missing,
        )
        y_slice = y_all[start_idx:end_idx].copy()
        delta = pd.Timedelta(minutes=horizon)
        for offset in range(n_t):
            if panel.timestamps[start_idx + offset] + delta > split_end_ts:
                y_slice[offset, :] = np.nan
        targets[:, :, h_i] = y_slice

    return targets


def create_sliding_sequences(
    feature_grid: np.ndarray,
    target_grid: np.ndarray,
    history_window_steps: int,
    zero_is_missing: bool = True,
    max_sequences: Optional[int] = None,
    require_any_valid_target: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble (M, L, F) sequences and (M, H) targets without crossing sensor boundaries.

    Invalid/missing targets are encoded as -1.0 in `y_seq` so `masked_mae_loss`
    ignores them cleanly. Returns `(X_seq, y_seq, valid_origin_grid_indices)` where
    `valid_origin_grid_indices` has shape `(M, 2)` storing `(t_offset, sensor_idx)`.
    """
    n_t, n_s, n_f = feature_grid.shape
    n_h = target_grid.shape[2]
    if n_t < history_window_steps:
        raise ValueError(
            f"Slice has {n_t} timestamps, fewer than history_window_steps={history_window_steps}."
        )

    origin_t = np.arange(history_window_steps - 1, n_t)
    # Identify valid targets per origin and sensor
    valid_t = np.isfinite(target_grid[origin_t])
    if zero_is_missing:
        valid_t &= target_grid[origin_t] > 0.0
    else:
        valid_t &= target_grid[origin_t] >= 0.0

    if require_any_valid_target:
        keep_mask = np.any(valid_t, axis=2)  # shape (len(origin_t), n_s)
    else:
        keep_mask = np.ones((len(origin_t), n_s), dtype=bool)

    rel_t_idx, s_idx = np.where(keep_mask)
    t_idx = origin_t[rel_t_idx]

    if max_sequences is not None and len(t_idx) > max_sequences:
        pick = np.linspace(0, len(t_idx) - 1, num=max_sequences, dtype=np.int64)
        t_idx = t_idx[pick]
        s_idx = s_idx[pick]

    num_samples = len(t_idx)
    x_seq = np.empty((num_samples, history_window_steps, n_f), dtype=np.float32)
    y_seq = np.full((num_samples, n_h), -1.0, dtype=np.float32)

    offsets = np.arange(-(history_window_steps - 1), 1, dtype=np.int64)
    # Vectorized window gathering: shape (num_samples, L)
    t_windows = t_idx[:, np.newaxis] + offsets[np.newaxis, :]
    x_seq[:] = feature_grid[t_windows, s_idx[:, np.newaxis], :]

    raw_y = target_grid[t_idx, s_idx, :]
    valid_y = np.isfinite(raw_y) & ((raw_y > 0.0) if zero_is_missing else (raw_y >= 0.0))
    y_seq[valid_y] = raw_y[valid_y]

    coords = np.column_stack([t_idx, s_idx]).astype(np.int64)
    return x_seq, y_seq, coords


def masked_mae_loss(y_true: Any, y_pred: Any) -> Any:
    """Masked MAE loss ignoring invalid/dropout target entries encoded as <= 0."""
    tf = _import_tf()
    mask = tf.cast(y_true > 0.0, tf.float32)
    abs_err = tf.abs(y_true - y_pred) * mask
    denom = tf.maximum(tf.reduce_sum(mask), 1.0)
    return tf.reduce_sum(abs_err) / denom


def build_lstm_model(
    num_features: int,
    num_horizons: int,
    lstm_cfg: LSTMForecastConfig,
) -> Any:
    """Construct and compile a simple 2-layer LSTM multi-horizon regressor."""
    tf = _import_tf()
    layers = tf.keras.layers

    inputs = tf.keras.Input(
        shape=(lstm_cfg.history_window_steps, num_features),
        name="sequence_input",
    )
    if lstm_cfg.lstm_units_2 > 0:
        x = layers.LSTM(lstm_cfg.lstm_units_1, return_sequences=True, name="lstm_1")(inputs)
        if lstm_cfg.dropout_rate > 0.0:
            x = layers.Dropout(lstm_cfg.dropout_rate, name="dropout_1")(x)
        x = layers.LSTM(lstm_cfg.lstm_units_2, return_sequences=False, name="lstm_2")(x)
    else:
        x = layers.LSTM(lstm_cfg.lstm_units_1, return_sequences=False, name="lstm_1")(inputs)

    if lstm_cfg.dropout_rate > 0.0:
        x = layers.Dropout(lstm_cfg.dropout_rate, name="dropout_2")(x)

    x = layers.Dense(lstm_cfg.dense_units, activation="relu", name="dense_hidden")(x)
    outputs = layers.Dense(num_horizons, activation="linear", name="horizon_outputs")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="roadguard_lstm_forecaster")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lstm_cfg.learning_rate),
        loss=masked_mae_loss,
    )
    return model


def load_lstm_model(model_path: Path) -> Any:
    """Load a saved Keras LSTM checkpoint with custom masked loss."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"LSTM checkpoint not found: {path}")
    tf = _import_tf()
    return tf.keras.models.load_model(
        path,
        custom_objects={"masked_mae_loss": masked_mae_loss},
    )


def predict_lstm_on_grid(
    model: Any,
    feature_grid: np.ndarray,
    history_window_steps: int,
    num_horizons: int,
    eval_batch_size: int = 4096,
    timestamp_chunk: int = 256,
) -> Tuple[np.ndarray, float]:
    """Run chunked LSTM inference over all valid origins [L-1..T_slice-1] in `feature_grid`.

    Returns `(pred_grid, inference_duration_sec)` where `pred_grid` has shape
    `(T_slice, N, H)` with leading `[0..L-2]` origins set to NaN.
    """
    n_t, n_s, n_f = feature_grid.shape
    pred_grid = np.full((n_t, n_s, num_horizons), np.nan, dtype=np.float32)
    offsets = np.arange(-(history_window_steps - 1), 1, dtype=np.int64)

    t0 = time.perf_counter()
    for t_start in range(history_window_steps - 1, n_t, timestamp_chunk):
        t_stop = min(n_t, t_start + timestamp_chunk)
        t_indices = np.arange(t_start, t_stop, dtype=np.int64)
        tt, ss = np.meshgrid(t_indices, np.arange(n_s, dtype=np.int64), indexing="ij")
        flat_t = tt.ravel()
        flat_s = ss.ravel()

        t_win = flat_t[:, np.newaxis] + offsets[np.newaxis, :]
        x_chunk = feature_grid[t_win, flat_s[:, np.newaxis], :]
        preds_flat = model.predict(x_chunk, batch_size=eval_batch_size, verbose=0).astype(np.float32)
        pred_grid[t_start:t_stop, :, :] = preds_flat.reshape(t_stop - t_start, n_s, num_horizons)

    elapsed = time.perf_counter() - t0
    return pred_grid, round(elapsed, 4)


def train_and_evaluate_lstm_for_dataset(
    panel: DatasetPanel,
    splits: SplitBoundaries,
    scaler_params: Dict[str, Dict[str, float]],
    forecast_cfg: ForecastingConfig,
    spec: DatasetForecastSpec,
    lstm_cfg: LSTMForecastConfig,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Train, checkpoint, and evaluate a multi-horizon LSTM on one dataset."""
    tf = _import_tf()
    np.random.seed(lstm_cfg.random_state)
    tf.keras.utils.set_random_seed(lstm_cfg.random_state)

    if not scaler_params:
        scaler_params = fit_train_scaler(
            panel.data,
            panel.feature_names,
            train_end=splits.train_end,
            zero_is_missing=spec.zero_is_missing,
        )

    speed_mat = panel.data[:, :, panel.speed_index]
    train_sensor_means = fit_historical_mean(
        speed_mat, train_end=splits.train_end, zero_is_missing=spec.zero_is_missing
    )

    train_grid = build_lstm_feature_grid(
        panel, 0, splits.train_end, scaler_params, train_sensor_means, zero_is_missing=spec.zero_is_missing
    )
    val_grid = build_lstm_feature_grid(
        panel, splits.train_end, splits.val_end, scaler_params, train_sensor_means, zero_is_missing=spec.zero_is_missing
    )
    test_grid = build_lstm_feature_grid(
        panel, splits.val_end, splits.total_timestamps, scaler_params, train_sensor_means, zero_is_missing=spec.zero_is_missing
    )

    y_train_grid = build_multihorizon_targets_for_slice(
        panel, 0, splits.train_end, forecast_cfg.horizons_minutes, zero_is_missing=spec.zero_is_missing
    )
    y_val_grid = build_multihorizon_targets_for_slice(
        panel, splits.train_end, splits.val_end, forecast_cfg.horizons_minutes, zero_is_missing=spec.zero_is_missing
    )
    y_test_grid = build_multihorizon_targets_for_slice(
        panel, splits.val_end, splits.total_timestamps, forecast_cfg.horizons_minutes, zero_is_missing=spec.zero_is_missing
    )

    x_tr, y_tr, _ = create_sliding_sequences(
        train_grid,
        y_train_grid,
        history_window_steps=lstm_cfg.history_window_steps,
        zero_is_missing=spec.zero_is_missing,
        max_sequences=lstm_cfg.max_train_sequences,
    )
    x_va, y_va, _ = create_sliding_sequences(
        val_grid,
        y_val_grid,
        history_window_steps=lstm_cfg.history_window_steps,
        zero_is_missing=spec.zero_is_missing,
        max_sequences=lstm_cfg.max_val_sequences,
    )

    dataset_dir = lstm_cfg.models_dir / panel.dataset_id
    checkpoint_path = dataset_dir / "lstm_multihorizon.keras"
    if save_artifacts:
        dataset_dir.mkdir(parents=True, exist_ok=True)

    model = build_lstm_model(
        num_features=len(LSTM_FEATURE_NAMES),
        num_horizons=len(forecast_cfg.horizons_minutes),
        lstm_cfg=lstm_cfg,
    )

    callbacks: List[Any] = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=lstm_cfg.early_stopping_patience,
            restore_best_weights=True,
        )
    ]
    if save_artifacts:
        callbacks.append(
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(checkpoint_path),
                monitor="val_loss",
                save_best_only=True,
            )
        )

    train_start = time.perf_counter()
    history = model.fit(
        x_tr,
        y_tr,
        validation_data=(x_va, y_va),
        epochs=lstm_cfg.epochs,
        batch_size=lstm_cfg.batch_size,
        shuffle=True,
        callbacks=callbacks,
        verbose=0,
    )
    training_duration_sec = round(time.perf_counter() - train_start, 4)

    # Free training sequence arrays before full test inference
    train_seq_count = int(len(x_tr))
    val_seq_count = int(len(x_va))
    del x_tr, y_tr, x_va, y_va
    gc.collect()

    if save_artifacts and checkpoint_path.exists():
        model = load_lstm_model(checkpoint_path)

    val_pred_grid, val_infer_sec = predict_lstm_on_grid(
        model,
        val_grid,
        history_window_steps=lstm_cfg.history_window_steps,
        num_horizons=len(forecast_cfg.horizons_minutes),
        eval_batch_size=lstm_cfg.eval_batch_size,
    )
    test_pred_grid, test_infer_sec = predict_lstm_on_grid(
        model,
        test_grid,
        history_window_steps=lstm_cfg.history_window_steps,
        num_horizons=len(forecast_cfg.horizons_minutes),
        eval_batch_size=lstm_cfg.eval_batch_size,
    )

    horizons_metrics: Dict[str, Any] = {}
    warm_idx = lstm_cfg.history_window_steps - 1
    for h_i, horizon in enumerate(forecast_cfg.horizons_minutes):
        steps = spec.horizon_to_steps(horizon)
        h_key = f"{horizon}min"
        val_m = compute_forecast_metrics(
            y_val_grid[warm_idx:, :, h_i],
            val_pred_grid[warm_idx:, :, h_i],
            zero_is_missing=spec.zero_is_missing,
        )
        test_m = compute_forecast_metrics(
            y_test_grid[warm_idx:, :, h_i],
            test_pred_grid[warm_idx:, :, h_i],
            zero_is_missing=spec.zero_is_missing,
        )
        horizons_metrics[h_key] = {
            "horizon_minutes": horizon,
            "horizon_steps": steps,
            "val": asdict(val_m),
            "test": asdict(test_m),
        }
        logger.info(
            "LSTM '%s' [%s]: test MAE=%.4f, RMSE=%.4f, MAPE=%.4f%%",
            panel.dataset_id,
            h_key,
            test_m.mae,
            test_m.rmse,
            test_m.mape_pct or 0.0,
        )

    history_dict = {
        k: [round(float(v), 6) for v in vals] for k, vals in history.history.items()
    }
    epochs_ran = len(history_dict.get("loss", []))
    best_epoch = int(np.argmin(history_dict["val_loss"]) + 1) if "val_loss" in history_dict else None

    result_payload: Dict[str, Any] = {
        "dataset_id": panel.dataset_id,
        "source_dataset": panel.source_dataset,
        "framework": f"tensorflow {tf.__version__}",
        "multi_horizon_strategy": "single_multi_output_model",
        "input_tensor_shape": [None, lstm_cfg.history_window_steps, len(LSTM_FEATURE_NAMES)],
        "output_tensor_shape": [None, len(forecast_cfg.horizons_minutes)],
        "num_sensors": len(panel.sensor_ids),
        "feature_names": list(LSTM_FEATURE_NAMES),
        "horizons": horizons_metrics,
        "training_summary": {
            "train_sequences_used": train_seq_count,
            "val_sequences_used": val_seq_count,
            "epochs_ran": epochs_ran,
            "best_epoch": best_epoch,
            "training_duration_sec": training_duration_sec,
            "val_inference_duration_sec": val_infer_sec,
            "test_inference_duration_sec": test_infer_sec,
            "history": history_dict,
        },
        "checkpoint_path": str(checkpoint_path) if save_artifacts else None,
    }

    if save_artifacts:
        (dataset_dir / "model_config.json").write_text(
            json.dumps(asdict(lstm_cfg), indent=2, default=str), encoding="utf-8"
        )
        (dataset_dir / "feature_order.json").write_text(
            json.dumps(list(LSTM_FEATURE_NAMES), indent=2), encoding="utf-8"
        )
        (dataset_dir / "scaling_parameters.json").write_text(
            json.dumps(
                {
                    "dataset_id": panel.dataset_id,
                    "zero_is_missing": spec.zero_is_missing,
                    "scaler_params": scaler_params,
                    "train_sensor_means": [round(float(x), 6) for x in train_sensor_means],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (dataset_dir / "training_metadata.json").write_text(
            json.dumps(result_payload["training_summary"], indent=2), encoding="utf-8"
        )
        (dataset_dir / "evaluation_metrics.json").write_text(
            json.dumps(result_payload, indent=2), encoding="utf-8"
        )

    return result_payload
