"""ROADGUARD Temporal Data Processing Module (A6).

Handles:
- Timestamp validation, timezone handling, and frequency verification.
- Detection of timestamp gaps or duplicates in time-series (e.g., METR-LA, PEMS-BAY).
- Time-based feature extraction (hour, day of week, month, is_weekend, day_of_year).
- Cyclical sine/cosine transformations for periodic temporal features (hour, month, day of week).
- Sliding-window and historical lag feature extraction without temporal leakage.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


@dataclass
class TemporalVerificationResult:
    """Result of temporal frequency and continuity check."""
    is_monotonic: bool
    is_regular: bool
    expected_freq: Optional[str]
    missing_intervals: int
    duplicate_timestamps: int
    start_time: Optional[pd.Timestamp]
    end_time: Optional[pd.Timestamp]


def verify_temporal_continuity(
    df: pd.DataFrame,
    timestamp_column: str = "timestamp",
    expected_freq: str = "5min",
) -> TemporalVerificationResult:
    """Verify that a time series is monotonic, regularly sampled, and free of invalid timestamps."""
    if timestamp_column not in df.columns:
        raise KeyError(f"Timestamp column '{timestamp_column}' not found in dataframe.")

    ts_series = pd.to_datetime(df[timestamp_column], errors="coerce")
    invalid_mask = ts_series.isnull()
    if invalid_mask.any():
        raise ValueError(f"Found {invalid_mask.sum()} invalid or unparseable timestamps in '{timestamp_column}'.")

    # Check duplicates
    duplicate_count = int(ts_series.duplicated().sum())

    # Check monotonicity
    is_monotonic = bool(ts_series.is_monotonic_increasing)

    # Sort to check gaps
    sorted_ts = ts_series.sort_values().reset_index(drop=True)
    start_time = sorted_ts.iloc[0]
    end_time = sorted_ts.iloc[-1]

    # Generate full expected range
    expected_range = pd.date_range(start=start_time, end=end_time, freq=expected_freq)
    missing_intervals = len(expected_range) - len(sorted_ts.unique())
    is_regular = missing_intervals == 0 and duplicate_count == 0

    return TemporalVerificationResult(
        is_monotonic=is_monotonic,
        is_regular=is_regular,
        expected_freq=expected_freq,
        missing_intervals=max(0, missing_intervals),
        duplicate_timestamps=duplicate_count,
        start_time=start_time,
        end_time=end_time,
    )


def extract_temporal_features(
    df: pd.DataFrame,
    timestamp_column: str = "timestamp",
    cyclical_encoding: bool = True,
) -> pd.DataFrame:
    """Extract standard temporal components and cyclical features.

    Features generated:
    - hour (0-23)
    - dayofweek (0-6)
    - month (1-12)
    - is_weekend (0 or 1)
    - hour_sin, hour_cos (cyclical 24h)
    - dow_sin, dow_cos (cyclical 7d)
    - month_sin, month_cos (cyclical 12m)
    """
    df_out = df.copy()
    ts = pd.to_datetime(df_out[timestamp_column], errors="coerce")

    df_out["hour"] = ts.dt.hour
    df_out["dayofweek"] = ts.dt.dayofweek
    df_out["month"] = ts.dt.month
    df_out["is_weekend"] = ts.dt.dayofweek.isin([5, 6]).astype(int)

    if cyclical_encoding:
        df_out["hour_sin"] = np.sin(2 * np.pi * df_out["hour"] / 24.0)
        df_out["hour_cos"] = np.cos(2 * np.pi * df_out["hour"] / 24.0)
        df_out["dow_sin"] = np.sin(2 * np.pi * df_out["dayofweek"] / 7.0)
        df_out["dow_cos"] = np.cos(2 * np.pi * df_out["dayofweek"] / 7.0)
        df_out["month_sin"] = np.sin(2 * np.pi * (df_out["month"] - 1) / 12.0)
        df_out["month_cos"] = np.cos(2 * np.pi * (df_out["month"] - 1) / 12.0)

    return df_out


def create_temporal_lags(
    df: pd.DataFrame,
    value_columns: List[str],
    lags: List[int],
    timestamp_column: Optional[str] = "timestamp",
) -> pd.DataFrame:
    """Generate historical lag observations strictly backward to prevent future data leakage.

    lags: list of positive integers (e.g. [1, 2, 3, 6, 12] for 5-min intervals).
    """
    df_out = df.copy()
    if timestamp_column and timestamp_column in df_out.columns:
        df_out = df_out.sort_values(by=timestamp_column).reset_index(drop=True)

    for col in value_columns:
        if col not in df_out.columns:
            continue
        for lag in lags:
            if lag <= 0:
                raise ValueError(f"Lag step must be strictly positive (got {lag}) to avoid data leakage.")
            df_out[f"{col}_lag_{lag}"] = df_out[col].shift(lag)

    return df_out
