"""Configuration for ROADGUARD A17/A18 traffic forecasting and baseline evaluation."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_HARMONIZED_PARQUET = (
    PROJECT_ROOT / "datasets" / "processed" / "harmonized" / "traffic_harmonized.parquet"
)
DEFAULT_FORECASTING_DIR = PROJECT_ROOT / "datasets" / "processed" / "traffic_forecasting"
DEFAULT_SPLITS_DIR = DEFAULT_FORECASTING_DIR / "splits"
DEFAULT_METADATA_DIR = DEFAULT_FORECASTING_DIR / "metadata"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports" / "traffic_forecasting"

SUPPORTED_INPUT_FEATURES: Tuple[str, ...] = (
    "traffic_speed",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "is_weekend",
    "is_rush_hour",
    "speed_lag_1",
    "speed_lag_2",
    "speed_rolling_mean",
    "speed_rolling_std",
    "speed_change",
)


@dataclass(frozen=True)
class DatasetForecastSpec:
    """Dataset-specific sampling and missing-value policy."""

    dataset_id: str
    source_dataset: str
    sampling_interval_minutes: int = 5
    unit: str = "mph"
    zero_is_missing: bool = True
    seasonal_period_minutes: int = 1440  # 24 hours (288 steps at 5-min sampling)

    def __post_init__(self) -> None:
        if not self.dataset_id or not self.dataset_id.strip():
            raise ValueError("dataset_id must be a non-empty string.")
        if self.sampling_interval_minutes <= 0:
            raise ValueError("sampling_interval_minutes must be > 0.")
        if self.seasonal_period_minutes <= 0:
            raise ValueError("seasonal_period_minutes must be > 0.")

    def horizon_to_steps(self, horizon_minutes: int) -> int:
        """Convert horizon in minutes to exact discrete sampling steps."""
        if horizon_minutes <= 0 or horizon_minutes % self.sampling_interval_minutes != 0:
            raise ValueError(
                f"Horizon {horizon_minutes}m is not supported by {self.sampling_interval_minutes}m "
                f"sampling interval for dataset '{self.dataset_id}'."
            )
        return horizon_minutes // self.sampling_interval_minutes


DEFAULT_DATASET_SPECS: Dict[str, DatasetForecastSpec] = {
    "metr_la": DatasetForecastSpec(
        dataset_id="metr_la",
        source_dataset="METR-LA",
        sampling_interval_minutes=5,
        unit="mph",
        zero_is_missing=True,
    ),
    "pems_bay": DatasetForecastSpec(
        dataset_id="pems_bay",
        source_dataset="PEMS-BAY",
        sampling_interval_minutes=5,
        unit="mph",
        zero_is_missing=True,
    ),
}


@dataclass(frozen=True)
class ForecastingConfig:
    """Centralized configuration for ROADGUARD traffic forecasting (A17/A18)."""

    target_column: str = "traffic_speed"
    target_unit: str = "mph"
    prediction_unit: str = "sensor"
    history_window_steps: int = 12  # 60 minutes at 5-min sampling
    horizons_minutes: Tuple[int, ...] = (15, 30, 60)
    input_features: Tuple[str, ...] = SUPPORTED_INPUT_FEATURES
    train_ratio: float = 0.70
    val_ratio: float = 0.10
    test_ratio: float = 0.20
    harmonized_parquet_path: Path = DEFAULT_HARMONIZED_PARQUET
    splits_dir: Path = DEFAULT_SPLITS_DIR
    metadata_dir: Path = DEFAULT_METADATA_DIR
    reports_dir: Path = DEFAULT_REPORTS_DIR
    dataset_specs: Dict[str, DatasetForecastSpec] = field(
        default_factory=lambda: dict(DEFAULT_DATASET_SPECS)
    )

    def __post_init__(self) -> None:
        if self.history_window_steps <= 0:
            raise ValueError("history_window_steps must be > 0.")
        if not self.horizons_minutes or any(h <= 0 for h in self.horizons_minutes):
            raise ValueError("horizons_minutes must contain positive integers.")
        ratio_sum = self.train_ratio + self.val_ratio + self.test_ratio
        if not (0.999 <= ratio_sum <= 1.001):
            raise ValueError(
                f"Split ratios must sum to 1.0, got {ratio_sum:.4f}."
            )
        if min(self.train_ratio, self.val_ratio, self.test_ratio) <= 0.0:
            raise ValueError("All split ratios (train, val, test) must be > 0.")
        if self.target_column not in self.input_features:
            # Target at time t is valid historical input when strictly <= t; check explicit policy
            pass
        object.__setattr__(self, "harmonized_parquet_path", Path(self.harmonized_parquet_path))
        object.__setattr__(self, "splits_dir", Path(self.splits_dir))
        object.__setattr__(self, "metadata_dir", Path(self.metadata_dir))
        object.__setattr__(self, "reports_dir", Path(self.reports_dir))
