"""Leakage-free data preparation for ROADGUARD A17/A18 traffic forecasting.

Key guarantees:
- Datasets (`metr_la`, `pems_bay`) are prepared independently; sensors are never merged.
- Chronological ordering and time-aware 70/10/20 splits (no random shuffling).
- Train-only scaler fitting (with zero-speed dropout masking on speed columns).
- Exact timestamp-delta horizon alignment (`ts + timedelta(minutes=H)`), preventing
  horizon drift across sampling gaps such as PEMS-BAY's DST spring-forward jump.
"""

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .forecasting_config import DatasetForecastSpec, ForecastingConfig

logger = logging.getLogger("roadguard.traffic.forecasting_data")


@dataclass
class DatasetPanel:
    """Aligned chronological 3D tensor (T, N, F) for a single traffic dataset."""

    dataset_id: str
    source_dataset: str
    timestamps: pd.DatetimeIndex
    sensor_ids: Tuple[str, ...]
    feature_names: Tuple[str, ...]
    data: np.ndarray  # shape (T, N, F), float32
    speed_index: int = 0


@dataclass
class SplitBoundaries:
    """Non-overlapping chronological split indices [0:train_end), [train_end:val_end), [val_end:T)."""

    total_timestamps: int
    train_end: int
    val_end: int

    @property
    def train_slice(self) -> slice:
        return slice(0, self.train_end)

    @property
    def val_slice(self) -> slice:
        return slice(self.train_end, self.val_end)

    @property
    def test_slice(self) -> slice:
        return slice(self.val_end, self.total_timestamps)


def load_dataset_dataframe(
    parquet_path: Path,
    dataset_id: str,
    feature_names: Sequence[str],
) -> pd.DataFrame:
    """Load only the required dataset_id and columns from traffic_harmonized.parquet."""
    path = Path(parquet_path)
    if not path.exists():
        raise FileNotFoundError(f"Harmonized traffic Parquet not found: {path}")

    cols = list(
        dict.fromkeys(
            ["dataset_id", "source_dataset", "sensor_id", "sensor_index", "timestamp", *feature_names]
        )
    )
    df = pd.read_parquet(
        path,
        columns=cols,
        filters=[("dataset_id", "==", dataset_id)],
    )
    if df.empty:
        raise ValueError(f"No records found for dataset_id='{dataset_id}' in {path}.")
    return df


def prepare_panel_from_dataframe(
    df: pd.DataFrame,
    dataset_id: str,
    feature_names: Sequence[str],
    target_column: str = "traffic_speed",
) -> DatasetPanel:
    """Convert a long-format DataFrame for one dataset into an aligned (T, N, F) panel."""
    subset = df[df["dataset_id"] == dataset_id].copy()
    if subset.empty:
        raise ValueError(f"No rows found for dataset_id='{dataset_id}'.")

    subset["timestamp"] = pd.to_datetime(subset["timestamp"], errors="raise")
    subset["sensor_id"] = subset["sensor_id"].astype(str)

    if "sensor_index" in subset.columns:
        sensor_meta = (
            subset[["sensor_id", "sensor_index"]]
            .drop_duplicates()
            .sort_values(["sensor_index", "sensor_id"])
        )
        sensor_ids = tuple(sensor_meta["sensor_id"].tolist())
    else:
        sensor_ids = tuple(sorted(subset["sensor_id"].unique().tolist()))

    timestamps = pd.DatetimeIndex(sorted(subset["timestamp"].unique()))
    n_t = len(timestamps)
    n_s = len(sensor_ids)
    n_f = len(feature_names)

    ts_to_row = {ts: i for i, ts in enumerate(timestamps)}
    sid_to_col = {sid: j for j, sid in enumerate(sensor_ids)}

    # Check duplicates of (sensor_id, timestamp)
    if subset.duplicated(subset=["sensor_id", "timestamp"]).any():
        raise ValueError(f"Duplicate (sensor_id, timestamp) rows detected in '{dataset_id}'.")

    row_idx = subset["timestamp"].map(ts_to_row).to_numpy(dtype=np.int64)
    col_idx = subset["sensor_id"].map(sid_to_col).to_numpy(dtype=np.int64)

    tensor = np.full((n_t, n_s, n_f), np.nan, dtype=np.float32)
    for f_i, feat in enumerate(feature_names):
        if feat not in subset.columns:
            raise KeyError(f"Required feature '{feat}' missing from dataset '{dataset_id}'.")
        tensor[row_idx, col_idx, f_i] = subset[feat].to_numpy(dtype=np.float32)

    source_dataset = (
        str(subset["source_dataset"].iloc[0])
        if "source_dataset" in subset.columns
        else dataset_id.upper()
    )
    speed_idx = list(feature_names).index(target_column) if target_column in feature_names else 0

    return DatasetPanel(
        dataset_id=dataset_id,
        source_dataset=source_dataset,
        timestamps=timestamps,
        sensor_ids=sensor_ids,
        feature_names=tuple(feature_names),
        data=tensor,
        speed_index=speed_idx,
    )


def compute_chronological_splits(
    total_timestamps: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
) -> SplitBoundaries:
    """Compute strictly chronological non-overlapping split boundaries."""
    if total_timestamps < 3:
        raise ValueError(f"Need at least 3 timestamps for train/val/test splits, got {total_timestamps}.")
    _ = test_ratio
    train_end = max(1, int(total_timestamps * train_ratio))
    val_end = max(train_end + 1, int(total_timestamps * (train_ratio + val_ratio)))
    if val_end >= total_timestamps:
        val_end = total_timestamps - 1
    return SplitBoundaries(
        total_timestamps=total_timestamps,
        train_end=train_end,
        val_end=val_end,
    )


def fit_train_scaler(
    panel_data: np.ndarray,
    feature_names: Sequence[str],
    train_end: int,
    zero_is_missing: bool = True,
) -> Dict[str, Dict[str, float]]:
    """Fit per-feature mean/std strictly on the training slice [0:train_end)."""
    train_slice = panel_data[:train_end]
    speed_like = {
        "traffic_speed",
        "speed_lag_1",
        "speed_lag_2",
        "speed_rolling_mean",
    }
    scaler_params: Dict[str, Dict[str, float]] = {}

    for f_idx, fname in enumerate(feature_names):
        vals = train_slice[:, :, f_idx].astype(np.float64).ravel()
        mask = np.isfinite(vals)
        if zero_is_missing and fname in speed_like:
            mask &= vals > 0.0
        valid = vals[mask]
        if valid.size == 0:
            mean_val = 0.0
            std_val = 1.0
        else:
            mean_val = float(np.mean(valid))
            std_val = float(np.std(valid))
            if std_val <= 1e-8 or not np.isfinite(std_val):
                std_val = 1.0
        scaler_params[fname] = {
            "mean": round(mean_val, 6),
            "std": round(std_val, 6),
            "train_valid_count": int(valid.size),
        }
    return scaler_params


def apply_scaler(
    panel_data: np.ndarray,
    feature_names: Sequence[str],
    scaler_params: Dict[str, Dict[str, float]],
) -> np.ndarray:
    """Apply previously fitted train scaler parameters without modifying NaNs."""
    scaled = panel_data.astype(np.float32, copy=True)
    for f_idx, fname in enumerate(feature_names):
        params = scaler_params[fname]
        mean_val = np.float32(params["mean"])
        std_val = np.float32(params["std"])
        scaled[:, :, f_idx] = (scaled[:, :, f_idx] - mean_val) / std_val
    return scaled


def build_horizon_targets(
    timestamps: pd.DatetimeIndex,
    speed_matrix: np.ndarray,
    horizon_minutes: int,
    zero_is_missing: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Align future target speed(t + horizon_minutes) by exact timestamp lookup.

    Returns:
    - y_target: float32 array of shape (T, N) with NaN where target timestamp is missing
      or outside range.
    - valid_target_mask: bool array of shape (T, N), True where target is finite and
      (> 0 if zero_is_missing else >= 0).
    """
    n_t, n_s = speed_matrix.shape
    ts_to_row = {ts: idx for idx, ts in enumerate(timestamps)}
    delta = pd.Timedelta(minutes=horizon_minutes)

    y_target = np.full((n_t, n_s), np.nan, dtype=np.float32)
    for t_idx, ts in enumerate(timestamps):
        target_row = ts_to_row.get(ts + delta)
        if target_row is not None:
            y_target[t_idx, :] = speed_matrix[target_row, :]

    valid_mask = np.isfinite(y_target)
    if zero_is_missing:
        valid_mask &= y_target > 0.0
    else:
        valid_mask &= y_target >= 0.0
    return y_target, valid_mask


def build_windowed_samples(
    panel: DatasetPanel,
    start_idx: int,
    end_idx: int,
    history_steps: int,
    horizon_minutes: int,
    zero_is_missing: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Construct supervised input windows X[t-L+1..t] and target y(ts[t] + H) inside [start_idx, end_idx).

    Both input window [t - history_steps + 1 .. t] and target timestamp (ts[t] + H)
    are constrained strictly inside [start_idx, end_idx) so splits never leak into
    adjacent splits.
    """
    speed_mat = panel.data[:, :, panel.speed_index]
    y_all, mask_all = build_horizon_targets(
        panel.timestamps, speed_mat, horizon_minutes=horizon_minutes, zero_is_missing=zero_is_missing
    )

    ts_to_row = {ts: idx for idx, ts in enumerate(panel.timestamps)}
    delta = pd.Timedelta(minutes=horizon_minutes)

    x_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    m_list: List[np.ndarray] = []
    origin_ts: List[pd.Timestamp] = []

    first_origin = start_idx + history_steps - 1
    for t in range(first_origin, end_idx):
        target_row = ts_to_row.get(panel.timestamps[t] + delta)
        if target_row is None or target_row >= end_idx:
            continue
        x_list.append(panel.data[t - history_steps + 1 : t + 1, :, :])
        y_list.append(y_all[t, :])
        m_list.append(mask_all[t, :])
        origin_ts.append(panel.timestamps[t])

    if not x_list:
        return (
            np.zeros((0, history_steps, len(panel.sensor_ids), len(panel.feature_names)), dtype=np.float32),
            np.zeros((0, len(panel.sensor_ids)), dtype=np.float32),
            np.zeros((0, len(panel.sensor_ids)), dtype=bool),
            pd.DatetimeIndex([]),
        )

    return (
        np.stack(x_list, axis=0),
        np.stack(y_list, axis=0),
        np.stack(m_list, axis=0),
        pd.DatetimeIndex(origin_ts),
    )


def prepare_forecasting_dataset(
    dataset_id: str,
    config: ForecastingConfig,
    df_override: Optional[pd.DataFrame] = None,
    save_outputs: bool = True,
) -> Dict[str, Any]:
    """Prepare chronological splits and train-only scaler metadata for one dataset."""
    if dataset_id not in config.dataset_specs:
        raise KeyError(f"Dataset '{dataset_id}' not configured in ForecastingConfig.dataset_specs.")
    spec: DatasetForecastSpec = config.dataset_specs[dataset_id]

    for horizon in config.horizons_minutes:
        spec.horizon_to_steps(horizon)  # validates sampling-frequency compatibility

    if df_override is not None:
        df = df_override
    else:
        df = load_dataset_dataframe(
            config.harmonized_parquet_path,
            dataset_id=dataset_id,
            feature_names=config.input_features,
        )

    panel = prepare_panel_from_dataframe(
        df=df,
        dataset_id=dataset_id,
        feature_names=config.input_features,
        target_column=config.target_column,
    )
    splits = compute_chronological_splits(
        len(panel.timestamps),
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
    )
    scaler_params = fit_train_scaler(
        panel.data,
        panel.feature_names,
        train_end=splits.train_end,
        zero_is_missing=spec.zero_is_missing,
    )
    scaled_data = apply_scaler(panel.data, panel.feature_names, scaler_params)

    split_info: Dict[str, Any] = {
        "dataset_id": dataset_id,
        "source_dataset": panel.source_dataset,
        "sampling_interval_minutes": spec.sampling_interval_minutes,
        "target_column": config.target_column,
        "target_unit": spec.unit,
        "history_window_steps": config.history_window_steps,
        "horizons_minutes": list(config.horizons_minutes),
        "input_features": list(panel.feature_names),
        "num_sensors": len(panel.sensor_ids),
        "total_timestamps": len(panel.timestamps),
        "splits": {
            "train": {
                "rows": splits.train_end,
                "start": str(panel.timestamps[0]),
                "end": str(panel.timestamps[splits.train_end - 1]),
            },
            "val": {
                "rows": splits.val_end - splits.train_end,
                "start": str(panel.timestamps[splits.train_end]),
                "end": str(panel.timestamps[splits.val_end - 1]),
            },
            "test": {
                "rows": splits.total_timestamps - splits.val_end,
                "start": str(panel.timestamps[splits.val_end]),
                "end": str(panel.timestamps[-1]),
            },
        },
    }

    output_paths: Dict[str, Path] = {}
    if save_outputs:
        config.splits_dir.mkdir(parents=True, exist_ok=True)
        config.metadata_dir.mkdir(parents=True, exist_ok=True)

        ts_str = np.asarray(panel.timestamps.strftime("%Y-%m-%d %H:%M:%S"), dtype="U19")
        sensor_arr = np.asarray(panel.sensor_ids, dtype="U")
        feat_arr = np.asarray(panel.feature_names, dtype="U")

        for name, sl in (("train", splits.train_slice), ("val", splits.val_slice), ("test", splits.test_slice)):
            npz_path = config.splits_dir / f"{dataset_id}_{name}.npz"
            np.savez_compressed(
                npz_path,
                raw_data=panel.data[sl],
                scaled_data=scaled_data[sl],
                timestamps=ts_str[sl],
                sensor_ids=sensor_arr,
                feature_names=feat_arr,
            )
            output_paths[f"{name}_npz"] = npz_path

        scaler_path = config.metadata_dir / f"{dataset_id}_scaler.json"
        scaler_path.write_text(json.dumps(scaler_params, indent=2), encoding="utf-8")
        output_paths["scaler_json"] = scaler_path

        info_path = config.metadata_dir / f"{dataset_id}_split_info.json"
        info_path.write_text(json.dumps(split_info, indent=2), encoding="utf-8")
        output_paths["split_info_json"] = info_path

    logger.info(
        "Prepared forecasting splits for '%s': train=%d, val=%d, test=%d timestamps across %d sensors",
        dataset_id,
        splits.train_end,
        splits.val_end - splits.train_end,
        splits.total_timestamps - splits.val_end,
        len(panel.sensor_ids),
    )
    return {
        "panel": panel,
        "splits": splits,
        "scaler_params": scaler_params,
        "scaled_data": scaled_data,
        "split_info": split_info,
        "output_paths": output_paths,
    }


def load_prepared_splits(
    dataset_id: str,
    config: ForecastingConfig,
) -> Tuple[DatasetPanel, SplitBoundaries, Dict[str, Dict[str, float]]]:
    """Load saved train/val/test .npz splits and train-only scaler metadata."""
    split_info_path = config.metadata_dir / f"{dataset_id}_split_info.json"
    scaler_path = config.metadata_dir / f"{dataset_id}_scaler.json"
    if not split_info_path.exists():
        raise FileNotFoundError(
            f"Prepared split metadata not found: {split_info_path}. Run training.traffic.prepare_data first."
        )
    split_info = json.loads(split_info_path.read_text(encoding="utf-8"))
    scaler_params = (
        json.loads(scaler_path.read_text(encoding="utf-8")) if scaler_path.exists() else {}
    )

    arrays = []
    ts_parts = []
    sensor_ids = None
    feature_names = None

    for part in ("train", "val", "test"):
        npz_path = config.splits_dir / f"{dataset_id}_{part}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Prepared split archive missing: {npz_path}")
        with np.load(npz_path, allow_pickle=False) as archive:
            arrays.append(archive["raw_data"])
            ts_parts.append(archive["timestamps"])
            if sensor_ids is None:
                sensor_ids = tuple(archive["sensor_ids"].tolist())
                feature_names = tuple(archive["feature_names"].tolist())

    full_data = np.concatenate(arrays, axis=0)
    full_ts = pd.DatetimeIndex(np.concatenate(ts_parts, axis=0))
    train_rows = int(split_info["splits"]["train"]["rows"])
    val_rows = int(split_info["splits"]["val"]["rows"])

    panel = DatasetPanel(
        dataset_id=dataset_id,
        source_dataset=str(split_info["source_dataset"]),
        timestamps=full_ts,
        sensor_ids=sensor_ids or (),
        feature_names=feature_names or (),
        data=full_data,
        speed_index=list(feature_names or ()).index(config.target_column),
    )
    splits = SplitBoundaries(
        total_timestamps=len(full_ts),
        train_end=train_rows,
        val_end=train_rows + val_rows,
    )
    return panel, splits, scaler_params
