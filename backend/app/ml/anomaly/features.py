"""Leakage-free feature preparation and persistence logic for ROADGUARD A30."""

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from backend.app.ml.traffic.forecasting_data import DatasetPanel

ANOMALY_FEATURE_NAMES: Tuple[str, ...] = (
    "traffic_speed_z",
    "clean_speed_change_z",
    "local_rolling_zscore_z",
    "conditional_hour_zscore_z",
    "rolling_std_z",
    "prev_speed_change_z",
    "hour_sin",
    "hour_cos",
    "is_weekend",
    "is_rush_hour",
)


@dataclass(frozen=True)
class AnomalyBaselineStats:
    """Train-only fitted robust conditional baselines and standardization parameters."""

    dataset_id: str
    sensor_ids: Tuple[str, ...]
    sensor_hour_median: np.ndarray  # (N, 24, 2)
    sensor_hour_mad: np.ndarray     # (N, 24, 2)
    sensor_median: np.ndarray       # (N,)
    raw_means: np.ndarray           # (len(ANOMALY_FEATURE_NAMES),)
    raw_stds: np.ndarray            # (len(ANOMALY_FEATURE_NAMES),)

    def to_npz_dict(self) -> Dict[str, Any]:
        return {
            "dataset_id": np.asarray([self.dataset_id]),
            "sensor_ids": np.asarray(self.sensor_ids, dtype=str),
            "sensor_hour_median": self.sensor_hour_median.astype(np.float32),
            "sensor_hour_mad": self.sensor_hour_mad.astype(np.float32),
            "sensor_median": self.sensor_median.astype(np.float32),
            "raw_means": self.raw_means.astype(np.float64),
            "raw_stds": self.raw_stds.astype(np.float64),
        }

    @classmethod
    def from_npz(cls, path: str) -> "AnomalyBaselineStats":
        with np.load(path, allow_pickle=False) as d:
            return cls(
                dataset_id=str(d["dataset_id"][0]),
                sensor_ids=tuple(str(s) for s in d["sensor_ids"]),
                sensor_hour_median=d["sensor_hour_median"],
                sensor_hour_mad=d["sensor_hour_mad"],
                sensor_median=d["sensor_median"],
                raw_means=d["raw_means"],
                raw_stds=d["raw_stds"],
            )


def _compute_unscaled_components(
    panel: DatasetPanel,
    start_idx: int,
    end_idx: int,
    sensor_hour_median: np.ndarray,
    sensor_hour_mad: np.ndarray,
    sensor_median: np.ndarray,
    expected_interval_minutes: int = 5,
    zero_is_outage: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute raw 10 anomaly features before Z-scaling plus valid & clean-transition masks."""
    f_map = {name: i for i, name in enumerate(panel.feature_names)}
    speed = panel.data[start_idx:end_idx, :, panel.speed_index].astype(np.float32)
    ts = panel.timestamps[start_idx:end_idx]
    n_t, n_s = speed.shape

    valid_mask = np.isfinite(speed)
    if zero_is_outage:
        valid_mask &= speed > 0.0
    else:
        valid_mask &= speed >= 0.0

    # Contiguous 5-min intervals only (breaks across DST or missing-interval gaps)
    interval_sec = expected_interval_minutes * 60.0
    contiguous_step = np.zeros(n_t, dtype=bool)
    if n_t > 1:
        diffs = np.diff(ts).astype("timedelta64[s]").astype(np.float64)
        contiguous_step[1:] = np.abs(diffs - interval_sec) < 1e-6

    clean_transition = np.zeros((n_t, n_s), dtype=bool)
    if n_t > 1:
        clean_transition[1:, :] = (
            contiguous_step[1:, np.newaxis] & valid_mask[1:, :] & valid_mask[:-1, :]
        )

    clean_speed_change = np.zeros((n_t, n_s), dtype=np.float32)
    clean_speed_change[1:, :] = np.where(
        clean_transition[1:, :], speed[1:, :] - speed[:-1, :], 0.0
    )

    prev_speed_change = np.zeros((n_t, n_s), dtype=np.float32)
    if n_t > 2:
        prev_valid = clean_transition[2:, :] & clean_transition[1:-1, :]
        prev_speed_change[2:, :] = np.where(prev_valid, clean_speed_change[1:-1, :], 0.0)

    rmean = panel.data[start_idx:end_idx, :, f_map["speed_rolling_mean"]].astype(np.float32)
    rstd = panel.data[start_idx:end_idx, :, f_map["speed_rolling_std"]].astype(np.float32)
    rmean_ok = np.isfinite(rmean) & (rmean > 0.0 if zero_is_outage else rmean >= 0.0)
    rstd_safe = np.where(np.isfinite(rstd) & (rstd > 1.5), rstd, 1.5)
    local_z = np.where(valid_mask & rmean_ok, (speed - rmean) / rstd_safe, 0.0).astype(np.float32)

    hours = ts.hour.to_numpy()
    is_wknd = (ts.dayofweek.to_numpy() >= 5).astype(np.int64)
    exp_med = sensor_hour_median[:, hours, is_wknd].T  # (n_t, n_s)
    exp_mad = sensor_hour_mad[:, hours, is_wknd].T
    fallback = np.repeat(sensor_median[np.newaxis, :], n_t, axis=0)
    exp_med = np.where(np.isfinite(exp_med) & (exp_med > 0.0), exp_med, fallback)
    exp_mad = np.where(np.isfinite(exp_mad) & (exp_mad > 1.5), exp_mad, 1.5)
    cond_z = np.where(valid_mask, (speed - exp_med) / exp_mad, 0.0).astype(np.float32)

    rstd_clean = np.where(np.isfinite(rstd), rstd, 0.0).astype(np.float32)
    h_sin = panel.data[start_idx:end_idx, :, f_map["hour_sin"]].astype(np.float32)
    h_cos = panel.data[start_idx:end_idx, :, f_map["hour_cos"]].astype(np.float32)
    wknd_mat = panel.data[start_idx:end_idx, :, f_map["is_weekend"]].astype(np.float32)
    rush_mat = panel.data[start_idx:end_idx, :, f_map["is_rush_hour"]].astype(np.float32)

    stacked = np.stack(
        [
            speed,
            clean_speed_change,
            local_z,
            cond_z,
            rstd_clean,
            prev_speed_change,
            h_sin,
            h_cos,
            wknd_mat,
            rush_mat,
        ],
        axis=-1,
    ).astype(np.float32)
    return stacked, valid_mask, clean_transition


def fit_anomaly_baseline_stats(
    panel: DatasetPanel,
    train_end: int,
    expected_interval_minutes: int = 5,
    zero_is_outage: bool = True,
) -> AnomalyBaselineStats:
    """Fit conditional sensor (hour x weekend) baselines and feature scalers strictly on train."""
    speed_tr = panel.data[:train_end, :, panel.speed_index].astype(np.float64)
    ts_tr = panel.timestamps[:train_end]
    hours_tr = ts_tr.hour.to_numpy()
    wknd_tr = (ts_tr.dayofweek.to_numpy() >= 5).astype(np.int64)
    n_s = len(panel.sensor_ids)

    valid_tr = np.isfinite(speed_tr)
    if zero_is_outage:
        valid_tr &= speed_tr > 0.0
    else:
        valid_tr &= speed_tr >= 0.0

    global_valid = speed_tr[valid_tr]
    global_med = float(np.median(global_valid)) if global_valid.size else 55.0

    sensor_median = np.full(n_s, global_med, dtype=np.float32)
    sensor_hour_median = np.full((n_s, 24, 2), np.nan, dtype=np.float32)
    sensor_hour_mad = np.full((n_s, 24, 2), np.nan, dtype=np.float32)

    for s in range(n_s):
        col_v = valid_tr[:, s]
        if col_v.any():
            sensor_median[s] = float(np.median(speed_tr[col_v, s]))
        for h in range(24):
            for w in (0, 1):
                m = col_v & (hours_tr == h) & (wknd_tr == w)
                if m.any():
                    vals = speed_tr[m, s]
                    med = float(np.median(vals))
                    mad = float(np.median(np.abs(vals - med))) * 1.4826
                    sensor_hour_median[s, h, w] = med
                    sensor_hour_mad[s, h, w] = max(mad, 1.5)

    unscaled_tr, valid_mask_tr, _ = _compute_unscaled_components(
        panel,
        0,
        train_end,
        sensor_hour_median,
        sensor_hour_mad,
        sensor_median,
        expected_interval_minutes=expected_interval_minutes,
        zero_is_outage=zero_is_outage,
    )

    n_f = len(ANOMALY_FEATURE_NAMES)
    raw_means = np.zeros(n_f, dtype=np.float64)
    raw_stds = np.ones(n_f, dtype=np.float64)
    valid_feats = unscaled_tr[valid_mask_tr]  # (M_valid, n_f)

    # First 6 features are Z-scored on train; last 4 cyclical/binary features kept intact
    for f_i in range(6):
        col_vals = valid_feats[:, f_i].astype(np.float64)
        raw_means[f_i] = float(np.mean(col_vals)) if col_vals.size else 0.0
        sd = float(np.std(col_vals)) if col_vals.size else 1.0
        raw_stds[f_i] = sd if sd > 1e-6 else 1.0

    return AnomalyBaselineStats(
        dataset_id=panel.dataset_id,
        sensor_ids=panel.sensor_ids,
        sensor_hour_median=sensor_hour_median,
        sensor_hour_mad=sensor_hour_mad,
        sensor_median=sensor_median,
        raw_means=raw_means,
        raw_stds=raw_stds,
    )


def build_anomaly_feature_slice(
    panel: DatasetPanel,
    start_idx: int,
    end_idx: int,
    stats: AnomalyBaselineStats,
    expected_interval_minutes: int = 5,
    zero_is_outage: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build leakage-free scaled (T_slice, N, 10) anomaly feature tensor and masks."""
    unscaled, valid_mask, clean_transition = _compute_unscaled_components(
        panel,
        start_idx,
        end_idx,
        stats.sensor_hour_median,
        stats.sensor_hour_mad,
        stats.sensor_median,
        expected_interval_minutes=expected_interval_minutes,
        zero_is_outage=zero_is_outage,
    )
    scaled = (unscaled - stats.raw_means.astype(np.float32)) / stats.raw_stds.astype(
        np.float32
    )
    return scaled.astype(np.float32), valid_mask, clean_transition


def apply_disruption_persistence(
    anomalous_mask: np.ndarray,
    valid_mask: np.ndarray,
    timestamps: pd.DatetimeIndex,
    persistence_steps: int = 3,
    expected_interval_minutes: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Escalate contiguous anomaly streaks (>= persistence_steps) to POSSIBLE_TRAFFIC_DISRUPTION."""
    n_t, n_s = anomalous_mask.shape
    streaks = np.zeros((n_t, n_s), dtype=np.int32)
    contiguous_ts = np.zeros(n_t, dtype=bool)
    if n_t > 1:
        diffs = np.diff(timestamps).astype("timedelta64[s]").astype(np.float64)
        contiguous_ts[1:] = np.abs(diffs - expected_interval_minutes * 60.0) < 1e-6

    for t in range(n_t):
        active = valid_mask[t] & anomalous_mask[t]
        if t == 0 or not contiguous_ts[t]:
            streaks[t] = active.astype(np.int32)
        else:
            streaks[t] = np.where(active, streaks[t - 1] + 1, 0)

    disruption_mask = streaks >= persistence_steps
    return disruption_mask, streaks
